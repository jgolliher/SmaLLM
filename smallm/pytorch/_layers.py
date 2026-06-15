"""SmaLLM Model layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# From: https://github.com/meta-llama/llama3/blob/main/llama/model.py:49
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """Precomputes the complex frequencies for Rotary Position Embeddings (RoPE).

    Calculates a matrix of complex numbers (polar coordinates) that represents
    the rotational frequencies for each dimension up to the maximum sequence length.

    Args:
        dim (int): The dimensionality of each attention head.
        end (int): The maximum sequence length to precompute frequencies for.
        theta (float): The base scale for the frequency calculations. Defaults to 10000.0.

    Returns:
        torch.Tensor: A complex tensor of shape (end, dim // 2) containing the
            rotational frequencies.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


# From: https://github.com/meta-llama/llama3/blob/main/llama/model.py:57
def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """Reshapes the precomputed frequencies to match the input tensor for broadcasting.

    Args:
        freqs_cis (torch.Tensor): The precomputed complex frequencies of shape (seq_len, head_dim // 2).
        x (torch.Tensor): The input tensor (Queries or Keys) reshaped as complex numbers,
            typically of shape (batch_size, seq_len, n_heads, head_dim // 2).

    Returns:
        torch.Tensor: The frequencies tensor reshaped to (1, seq_len, 1, head_dim // 2)
            so it can be broadcast-multiplied with the input tensor.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


# From: https://github.com/meta-llama/llama3/blob/main/llama/model.py:65
def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies Rotary Position Embeddings (RoPE) to the Queries and Keys.

    This function reshapes the real-valued Query and Key tensors into complex numbers,
    rotates them in the complex plane using the precomputed frequencies, and then
    reshapes them back to real numbers. This natively injects relative positional
    information into the attention mechanism.

    Args:
        xq (torch.Tensor): The Query tensor of shape (batch_size, seq_len, n_heads, head_dim).
        xk (torch.Tensor): The Key tensor of shape (batch_size, seq_len, n_heads, head_dim).
        freqs_cis (torch.Tensor): The precomputed frequencies for the current sequence length.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The rotated Query and Key tensors, cast back
            to their original data types and shapes.
    """
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class CausalSelfAttention(nn.Module):
    """A multi-head causal self-attention layer with FlashAttention support.

    This module splits the input embedding into multiple heads, projects them
    into Query, Key, anv Value spaces, and applies a causal mask to enforce
    autoregressive generation during training.

    Attributes:
        d_model (int): Total dimension of the input embeddings.
        n_heads (int): Number of parallel attention heads.
        head_dim (int): Dimensionality of each individual attention head.
        qkv_proj (nn.Linear): Linear layer for combined Q, K, and V projections.
        out_proj (nn.Linear): Linear leyer to project concatenated head outputs
            back to ``d_model`` space.
        q_norm (nn.RMSNorm): Per-head QK-norm applied to queries before RoPE.
        k_norm (nn.RMSNorm): Per-head QK-norm applied to keys before RoPE.
    """

    def __init__(
        self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0
    ):
        """Initializes the CausalSelfAttention layer.

        Args:
            d_model: Total dimension of the input embeddings.
            n_heads: Number of parallel attention heads.
            max_seq_len: Maximum sequence length (i.e., context window)
                the model supports.

        Raises:
            AssertionError: If ``d_model`` is not divisible by ``n_heads``.
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise AssertionError("'d_model' must be divisible by 'n_heads'.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        # Combined QKV projection
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        # QK-norm: per-head RMSNorm on queries and keys (applied before RoPE).
        # Stabilizes attention logits and lets training tolerate a higher LR.
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

        # Flag the residual projection for GPT-2 scaled init (see SmaLLM._init_weights)
        self.out_proj.SCALE_INIT = True

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass for causal multi-head self-attention.

        Args:
            x: Input tensor of shape (``batch_size``, ``sequence_length``, ``embedding_dim``),
                conventionally denoted as (B, T, C).

        Returns:
            A torch.Tensor of shape (B, T, C) representing the attention-weighted
            contextualized representations.
        """
        B, T, C = x.shape  # batch_size, sequence_length, embedding_dim

        # Project and split Q, K, V
        # qkv shape: (B, T, 3 * C)
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape for multi-head attention: (B, T, n_heads, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # QK-norm (per head, over head_dim) before applying RoPE
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # Transpose to (B, n_heads, T, head_dim) for attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        # Efficient scaled-dot product attention (will use FlashAttention if
        # hardware supports it). is_causal=True applies the lower-triangular
        # causal mask internally without materializing it.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # Concatenate heads back together (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """A SwiGLU feed-forward network used in Transformer blocks.

    Implements the gated SwiGLU variant (Shazeer, 2020) used by Llama-family
    models: a gate projection and an up projection are combined as
    ``SiLU(gate(x)) * up(x)`` before the down projection. All projections are
    bias-free. The hidden dimension is set to ~8/3 * d_model (rounded up to a
    multiple of 64) so the parameter count stays close to a standard 4x GELU MLP
    despite the extra projection.

    Attributes:
        gate_proj (nn.Linear): Projection feeding the SiLU gate.
        up_proj (nn.Linear): Projection multiplied elementwise by the gated value.
        down_proj (nn.Linear): Projection back to d_model (the residual output).
        dropout (nn.Dropout): Dropout applied after the down projection.
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        """Initializes the SwiGLU FeedForward network.

        Args:
            d_model: Total dimension of the input embeddings.
            dropout: Dropout rate applied after the down projection.
        """
        super().__init__()
        # ~8/3 * d_model keeps the param count close to a 4x GELU MLP (which has
        # two matrices instead of three); round up to a multiple of 64 for
        # Tensor-Core-friendly matmul shapes.
        hidden = int(8 * d_model / 3)
        hidden = 64 * ((hidden + 63) // 64)

        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Flag the residual projection for GPT-2 scaled init (see SmaLLM._init_weights)
        self.down_proj.SCALE_INIT = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass for the SwiGLU network.

        Args:
            x: Input tensor from the attention block, shape (B, T, C).

        Returns:
            A torch.Tensor of shape (B, T, C) after the gated expansion and projection.
        """
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(x))


class TransformerBlock(nn.Module):
    """A single Decoder-only Transformer layer utilizing pre-layer normalization.

    This block chains causal multi-head attention and a feed-forward network
    together using RMSNorm and residual add operations to combat vanishing gradients.
    It is an implementation of the Decoder from the original Transformer paper and
    is essentially equal to the `nn.TransformerDecoderLayer`.

    Attributes:
        ln1 (nn.RMSNorm): Layer normalization applied before self-attention.
        attn (CausalSelfAttention): Causal self-attention layer module.
        ln2 (nn.RMSNorm): Layer normalization applied before the feed-forward network.
        ffn (FeedForward): Feed-forward network (swappable for MoE).
    """

    def __init__(
        self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0
    ):
        """Initializes the TransformerBlock.

        Args:
            d_model: Total dimension of the input embeddings.
            n_heads: Number of parallel attention heads.
            max_seq_len: Maximum context window.
        """
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.RMSNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass with pre-LN residual connections.

        Args:
            x: Input token hidden states of tensor shape (B, T, C).

        Returns:
            A torch.Tensor of shape (B, T, C) with contextualized sequence
                representations
        """
        # Pre-LN residual connections
        x = x + self.attn(self.ln1(x), freqs_cis)
        x = x + self.ffn(self.ln2(x))
        return x
