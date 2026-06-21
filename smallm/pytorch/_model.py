"""SmaLLM Model Architecture."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ._layers import TransformerBlock, precompute_freqs_cis


class SmaLLM(nn.Module):
    """A modular Decoder-only language model.

    This architecture features token and absolute positional embedding lookups,
    a configurable stack of sequence-processing Transformer blocks, and a
    language model head to project hidden states to vocabulary token probabilities.

    Attributes:
        max_seq_len (int): Maximum sequence context window.
        token_embedding (nn.Embedding): Token vocabulary embedding lookup.
        blocks (nn.ModuleList): Sequential stack of Transformer blocks.
        ln_f (nn.RMSNorm): Final layer normalization before output projection.
        lm_head (nn.Linear): Projection head evaluating output token logits.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_seq_len: int,
        dropout: float = 0.0,
        loss_chunk_size: int | None = 8192,
    ):
        """Initializes the main language model.

        Args:
            vocab_size: Complete count of tokens within the tokenizer vocabulary.
            d_model: Core hidden dimension width of the model embeddings.
            n_heads: Number of parallel attention heads.
            n_layers: The depth or total number of Transformer blocks to stack.
            max_seq_len: Maximum sequence context window length.
            dropout: Dropout rate. Defaults to 0.0 for pre-training.
            loss_chunk_size: Number of token positions whose logits are
                materialized at once when computing the training loss. Smaller
                values trade a little recompute for much lower peak VRAM (see
                :meth:`_chunked_loss`). ``None`` disables chunking and falls back
                to the classic full-logits path (which also returns the logits).
        """

        super().__init__()
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.loss_chunk_size = loss_chunk_size

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)

        # RoPE
        freqs = precompute_freqs_cis(dim=d_model // n_heads, end=max_seq_len)
        self.register_buffer("freq_cis", freqs, persistent=False)

        # Transformer stack
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, max_seq_len, dropout)
                for _ in range(n_layers)
            ]
        )

        # Final norm and output projection head
        self.ln_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Initialize all weights, then tie (so the shared tensor is initialized once)
        self.apply(self._init_weights)

        # Weight tying: embedding and output projection share one weight matrix
        self.token_embedding.weight = self.lm_head.weight

    def _init_weights(self, module: nn.Module):
        """Initializes weights of the model according to GPT-2 standard.

        Linear and embedding weights are drawn from N(0, 0.02). Residual output
        projections (flagged with ``SCALE_INIT``) are additionally scaled by
        ``1 / sqrt(2 * n_layers)`` so the residual stream variance does not grow
        with depth (GPT-2 / nanoGPT convention).
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "SCALE_INIT", False):
                std /= math.sqrt(2 * self.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Runs the forward pass through the full model stack and evaluates loss.

        Args:
            idx: LongTensor of input token indices, shape (``batch_size``, ``seq_len``)
                or (B, T).
            targets: Optional LongTensor of shifted target indices matching shape (B, T).
                Tokens marked with `-100` are ignored by cross-entropy during fine-tuning.

        Returns:
             A tuple containing:
                * logits (torch.Tensor or None): Token probability scores before
                    softmax, shape (B, T, vocab_size). This is ``None`` on the
                    memory-efficient training path (``targets`` given and
                    ``loss_chunk_size`` set), because the full logits tensor is
                    never materialized; see :meth:`_chunked_loss`. It is returned
                    for inference (no ``targets``) and when chunking is disabled.
                * loss (torch.Tensor or None): Calculated cross-entropy scalar loss
                    value if targets evaluated, otherwise None.

        Raises:
            AssertionError: If incoming sequence length ``T`` exceeds ``max_seq_len``
                context.
        """
        B, T = idx.shape
        assert (
            T <= self.max_seq_len
        ), f"Cannot forward sequence of length {T}, max is {self.max_seq_len}"

        # Slice freq_cis to the current sequence length
        freqs_cis = self.freq_cis[:T]

        # Combined lookups: Shape transitions from (B, T) to (B, T, C)
        x = self.token_embedding(idx)
        x = self.drop(x)

        # Forward through the stacked blocks
        for block in self.blocks:
            x = block(x, freqs_cis)

        x = self.ln_f(x)

        # Inference (no targets): materialize the full logits as the caller needs
        # them to sample. The big (B, T, vocab) tensor is unavoidable here, but
        # inference has no backward pass, so nothing is saved for gradients.
        if targets is None:
            logits = self.lm_head(x)  # Shape: (B, T, vocab_size)
            return logits, None

        # Classic path: full logits + a single cross-entropy. Kept for callers
        # that explicitly want the logits during training and have the VRAM.
        if self.loss_chunk_size is None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,  # Masked prompts during fine-tuning
            )
            return logits, loss

        # Memory-efficient training path: never build the full logits tensor.
        return None, self._chunked_loss(x, targets)

    def _chunked_loss(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy loss without ever materializing the full logits tensor.

        Why this exists:
            The output head projects every position to the vocabulary, so the
            logits have shape (B*T, vocab_size). For a small model with a large
            vocabulary this single tensor dominates VRAM: the bf16 logits, the
            fp32 copy that ``cross_entropy`` makes internally under autocast, and
            the softmax probabilities autograd saves for backward together cost
            several GB, far more than the rest of the network combined.

        The two ideas (see also the project notes):
            1. Chunk the positions. We loop over the B*T rows in blocks of
               ``loss_chunk_size`` and only ever hold one block of logits at a
               time, so peak logit memory drops from (B*T, vocab) to
               (chunk, vocab).
            2. Checkpoint each block. A plain loop would still lose the savings
               at backward, because autograd keeps every block's logits alive
               until ``.backward()`` runs. Wrapping each block in
               ``checkpoint`` discards its logits after the forward and
               recomputes them block-by-block during backward, so the blocks
               never coexist in either direction. This trades a little extra
               compute (one recomputed head matmul per block) for the memory.
               ``use_reentrant=False`` is the modern checkpoint variant and
               preserves the bf16 autocast state during the recompute.

        Numerics:
            We accumulate the summed loss over blocks and divide once by the
            number of non-ignored targets at the end. That is bit-for-bit the
            same as a single ``cross_entropy(..., reduction="mean")`` over all
            positions, including correct handling of ``-100`` masked targets
            (whose count varies per block during fine-tuning).

        Args:
            x: Final hidden states after ``ln_f``, shape (B, T, C).
            targets: Target token indices, shape (B, T). ``-100`` is ignored.

        Returns:
            torch.Tensor: The scalar mean cross-entropy loss.
        """
        x = x.reshape(-1, x.size(-1))  # (B*T, C)
        targets = targets.reshape(-1)  # (B*T,)
        chunk = self.loss_chunk_size

        # Total valid (non-ignored) targets, computed once for the final mean.
        n_valid = (targets != -100).sum().clamp(min=1)

        loss_sum = x.new_zeros((), dtype=torch.float32)
        for start in range(0, x.size(0), chunk):
            x_chunk = x[start : start + chunk]
            t_chunk = targets[start : start + chunk]
            loss_sum = loss_sum + checkpoint(
                self._loss_on_chunk, x_chunk, t_chunk, use_reentrant=False
            )

        return loss_sum / n_valid

    def _loss_on_chunk(
        self, x_chunk: torch.Tensor, t_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Summed cross-entropy for one block of positions (the checkpointed unit).

        Projecting to the vocabulary and reducing happen together inside the
        checkpoint, so the (chunk, vocab) logits live only for the duration of
        this call and are recomputed, not stored, for backward. ``reduction``
        is ``"sum"`` because the caller divides by the global valid-token count.
        """
        logits = self.lm_head(x_chunk)  # (chunk, vocab_size)
        return F.cross_entropy(
            logits, t_chunk, ignore_index=-100, reduction="sum"
        )
