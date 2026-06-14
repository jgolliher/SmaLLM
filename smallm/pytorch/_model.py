"""SmaLLM Model Architecture."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._layers import TransformerBlock, precompute_freqs_cis, apply_rotary_emb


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
    ):
        """Initializes the main language model.

        Args:
            vocab_size: Complete count of tokens within the tokenizer vocabulary.
            d_model: Core hidden dimension width of the model embeddings.
            n_heads: Number of parallel attention heads.
            n_layers: The depth or total number of Transformer blocks to stack.
            max_seq_len: Maximum sequence context window length.
            dropout: Dropout rate. Defaults to 0.0 for pre-training.
        """

        super().__init__()
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers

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
                * logits (torch.Tensor): Token probability scores before softmax,
                    shape (B, T, vocab_size).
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
        logits = self.lm_head(x)  # Shape: (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten tensors for cross-entropy computation (B * T, vocab_size) vs (B * T)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,  # Masked prompts during fine-tuning
            )

        return logits, loss
