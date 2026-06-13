"""SmaLLM Model layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        mask (torch.Tensor): A lower-triangular matrix buffer of shape
            (1,1 ``max_seq_len``, ``max_seq_len``) used to mask future tokens.
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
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

        # Lower-triangular causal mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)).view(
                1, 1, max_seq_len, max_seq_len
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        # Reshape for multi-head attention: (B, T, n_heads, head_dim) -> Transpose to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply causal mask slice matching current sequence length
        # attn_mask will be True where we want to ignore tokens
        attn_mask = self.mask[:, :, :T, :T] == 0

        # Efficient scaled-dot product attention (will use FlashAttention if hardware supports it)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )

        # Concatenate heads back together (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """A standard multi-layer perceptron block used in Transformer blocks.

    This module maps features up into a higher-dimensional space, applies a
    non-linear activation function, and maps them back down to the model dimension..

    Attributes:
        net (nn.Sequential): Sequential container managing the scaling up,
            GELU activation, and scaling back down operations.
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        """Initializes the FeedForward network.

        Args:
            d_model: Total dimension of the input embeddings.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), 
            nn.GELU(), 
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass for the FeedForward network.

        Args:
            x: Input tensor from the attention block, shape (B, T, C).

        Returns:
            A torch.Tensor of shape (B, T, C) after non-linear expansion and projection.
        """
        return self.net(x)


class TransformerBlock(nn.Module):
    """A single Decoder-only Transformer layer utilizing pre-layer normalization.

    This block chains causal multi-head attention and a feed-forward network
    together using LayerNorm and residual add operations to combat vanishing gradients.
    It is an implementation of the Decoder from the original Transformer paper and
    is essentially equal to the `nn.TransformerDecoderLayer`.

    Attributes:
        ln1 (nn.LayerNorm): Layer normalization applied before self-attention.
        attn (CausalSelfAttention): Causal self-attention layer module.
        ln2 (nn.LayerNorm): Layer normalization applied before the feed-forward network.
        ffn (FeedForward): Feed-forward network (swappable for MoE).
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        """Initializes the TransformerBlock.

        Args:
            d_model: Total dimension of the input embeddings.
            n_heads: Number of parallel attention heads.
            max_seq_len: Maximum context window.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executes the forward pass with pre-LN residual connections.

        Args:
            x: Input token hidden states of tensor shape (B, T, C).

        Returns:
            A torch.Tensor of shape (B, T, C) with contextualized sequence
                representations
        """
        # Pre-LN residual connections
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
