import warnings

import torch
from torch import nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (RoPE).

    Encodes absolute position by rotating pairs of dimensions in the
    input by position-dependent angles. Applied identically to queries
    and keys so that their dot product depends on relative position.

    Args:
        dim: Head dimension (must be even). Rotation frequencies are
            computed for dim // 2 pairs.
        base: Frequency base (higher = slower decay of high-freq terms).
    """

    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, x, seq_len):
        """Apply rotary embeddings to queries or keys.

        Args:
            x: (B, H, S, D) float — queries or keys.
            seq_len: int — sequence length S.

        Returns:
            (B, H, S, D) float — rotated input.
        """
        
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype) # type: ignore
        freqs = torch.outer(t, self.inv_freq) # type: ignore
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MultiheadSelfAttention(nn.Module):
    """Multi-head self-attention with optional RoPE and proportional attention.

    Projects input to Q, K, V via a fused linear layer, applies optional
    rotary position embeddings, then computes scaled dot-product attention
    via ``F.scaled_dot_product_attention``.

    Supports two additive attention biases (combined when both present):
      - **key_padding_mask**: -inf for padding positions.
      - **size** (proportional attention): log(m) bias where m is the
        number of original tokens each merged token represents, so that
        larger groups receive proportionally more attention weight.
        Formula: A = softmax(QK^T / sqrt(d) + log(m)).

    Args:
        embed_dim: Total embedding dimension (split across heads).
        num_heads: Number of attention heads.
        rope: Enable rotary position embeddings.
        rope_base: Frequency base for RoPE.
    """

    def __init__(self, embed_dim, num_heads, rope=False, rope_base=10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim

        if self.head_dim % 8 != 0 or self.head_dim > 256:
            warnings.warn(
                f"head_dim={self.head_dim} is not a multiple of 8 or exceeds 256. "
                "FlashAttention will not be used by scaled_dot_product_attention.",
                stacklevel=2
            )

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.rope = RotaryEmbedding(self.head_dim, base=rope_base) if rope else None

    def forward(self, x, key_padding_mask=None, size=None):
        """Compute multi-head self-attention.

        Args:
            x: (B, S, D) float — input sequence.
            key_padding_mask: (B, S) bool or None — True for padding tokens.
            size: (B, S) float or None — token sizes for proportional attention.

        Returns:
            (B, S, D) float — attention output.
        """

        B, S, _ = x.shape

        qkv = self.qkv_proj(x).view(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, S)
            k = self.rope(k, S)

        if (x.is_cuda and q.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and size is None and key_padding_mask is None):
            warnings.warn(
                "MultiheadSelfAttention running on CUDA with FP32. "
                "FlashAttention requires FP16 or BF16. "
                "Use torch.autocast or .half()/.bfloat16() for FlashAttention.",
                stacklevel=2
            )

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros(B, 1, 1, S, device=x.device, dtype=q.dtype)
            attn_mask.masked_fill_(key_padding_mask[:, None, None, :], float('-inf'))

        # proportional attention
        if size is not None:
            size_bias = torch.log(size.clamp(min=1.0))[:, None, None, :]
            if attn_mask is None:
                attn_mask = size_bias.to(q.dtype)
            else:
                attn_mask = attn_mask + size_bias.to(q.dtype)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, S, self.embed_dim)

        return self.out_proj(out)


class TokenMergingTransformerBlock(nn.Module):
    """Pre-norm transformer block with windowed attention and token merging.

    Splits the sequence into non-overlapping windows of ``window_size``
    tokens (right-padding if needed), applies self-attention with
    proportional attention bias within each window, then optionally
    merges tokens via ``token_merger`` (DTEM) to physically reduce the
    sequence length.

    Flow:
        1. Compute token sizes from S (number of original nucleotides
           each token covers) for proportional attention.
        2. Pad sequence to a multiple of window_size.
        3. Windowed self-attention with residual (pre-norm).
        4. If token_merger: merge within each window, compose the local
           merge source matrix with the global S via S_out = S_local @ S,
           then strip dead (all-padding) tokens.
        5. FFN with residual (pre-norm).

    The token_merger must accept ``pad_mask_4d`` and set merge logits
    involving padding tokens to -inf so padding is never merged with
    real tokens.

    Args:
        dim: Hidden dimension D.
        num_heads: Attention heads.
        window_size: Tokens per attention window.
        token_merger: Merge module (e.g. DTEMMerger) or None.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(
            self,
            dim: int,
            num_heads: int,
            window_size: int = 16,
            token_merger: nn.Module = None, # type: ignore
            use_rope: bool = False):

        super().__init__()

        self.window_size = window_size
        self.ln1  = nn.LayerNorm(dim)
        self.attn = MultiheadSelfAttention(dim, num_heads, rope=use_rope)
        self.token_merger = token_merger
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x: torch.Tensor, S: torch.Tensor, r: int = None) -> tuple[torch.Tensor, torch.Tensor]: # type: ignore
        """Windowed attention, optional merge, then FFN.

        Args:
            x: (B, S, D) float — token embeddings.
            S: (B, S, N) float — source matrix mapping tokens to nucleotides.
            r: int or None — merge rate override (tokens removed per window).

        Returns:
            x: (B, S', D) float — output embeddings, S' <= S.
            S: (B, S', N) float — updated source matrix.
        """

        b, s, d = x.shape
        L_orig  = S.shape[2]

        size = S.sum(dim=-1)

        pad_len  = (self.window_size - s % self.window_size) % self.window_size
        s_padded = s + pad_len

        pad_mask = torch.zeros((b, s_padded), dtype=torch.bool, device=x.device)

        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
            S = F.pad(S, (0, 0, 0, pad_len))
            pad_mask[:, s:] = True
            size = F.pad(size, (0, pad_len), value=1.0)

        num_windows = s_padded // self.window_size

        x_win_4d    = x.view(b, num_windows, self.window_size, d)
        pad_mask_4d = pad_mask.view(b, num_windows, self.window_size)

        x_attn_in     = x_win_4d.view(b * num_windows, self.window_size, d)
        pad_mask_attn = pad_mask_4d.view(b * num_windows, self.window_size)
        size_attn     = size.view(b * num_windows, self.window_size)

        x_ln = self.ln1(x_attn_in)
        attn_out = self.attn(x_ln, key_padding_mask=pad_mask_attn, size=size_attn)

        x_win_4d = x_win_4d + attn_out.view(b, num_windows, self.window_size, d)

        if self.token_merger is not None:
            x_win_4d, S_local = self.token_merger(x_win_4d, pad_mask_4d, r=r)

            S_win_4d  = S.view(b, num_windows, self.window_size, L_orig)
            S_out_win = torch.matmul(S_local.float(), S_win_4d.float())

            w_new = x_win_4d.shape[2]

            x = x_win_4d.reshape(b, num_windows * w_new, d)
            S = S_out_win.reshape(b, num_windows * w_new, L_orig)

            # Assumes all batch elements have the same sequence length
            # (same padding pattern → same dead token positions).
            actual_tokens = S.sum(dim=-1)[0] > 0
            x = x[:, actual_tokens]
            S = S[:, actual_tokens]
        else:
            x = x_win_4d.view(b, s_padded, d)

            if pad_len > 0:
                x = x[:, :s, :]
                S = S[:, :s, :]

        x = x + self.mlp(self.ln2(x))

        return x, S



class LatentBlock(nn.Module):
    """Pre-norm transformer block with full-sequence attention and optional ToMe.

    Standard pre-norm transformer block (self-attention + FFN) operating
    on the full token sequence (no windowing). Optionally applies a
    ToMeMerger between the attention and FFN stages to reduce the token
    count via bipartite soft matching.

    Used in both the LatentEncoder (with ToMeMerger) and LatentDecoder
    (token_merger=None).

    Args:
        dim: Hidden dimension D.
        num_heads: Attention heads.
        token_merger: Merge module (e.g. ToMeMerger) or None.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(self, dim: int, num_heads: int, token_merger: nn.Module | None = None, use_rope: bool = False):

        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn  = MultiheadSelfAttention(dim, num_heads, rope=use_rope)
        self.token_merger = token_merger
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(
            self, x: torch.Tensor, apply_tome: bool = False,
            S: torch.Tensor = None, size: torch.Tensor = None, # type: ignore
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-sequence attention, optional ToMe merge, then FFN.

        Args:
            x: (B, L, D) float — token embeddings.
            apply_tome: If True and token_merger is set, merge after attention.
            S: (B, L, D) float or None — ToMe source tracking matrix.
            size: (B, L) float or None — token sizes for ToMe weighted averaging.

        Returns:
            x:    (B, L', D) float — output embeddings, L' <= L.
            S:    (B, L', D) float or None — updated source matrix.
            size: (B, L')    float or None — updated token sizes.
        """

        # No proportional attention here: size-weighting is handled by
        # ToMe's merge_wavg, unlike the local encoder's log(m) bias.
        x = x + self.attn(self.norm1(x))

        if apply_tome and self.token_merger is not None:
            x, S, size = self.token_merger(x, S, size)

        x = x + self.mlp(self.norm2(x))

        return x, S, size


class LocalDecoderBlock(nn.Module):
    """Pre-norm transformer block with windowed attention (no merging).

    Same windowed attention structure as TokenMergingTransformerBlock but
    without token merging or proportional attention — all tokens have
    size 1 since the sequence has been unmerged back to the original
    length before reaching the decoder.

    Args:
        dim: Hidden dimension D.
        num_heads: Attention heads.
        window_size: Tokens per attention window.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(self, dim: int, num_heads: int, window_size: int = 16, use_rope: bool = False):

        super().__init__()

        self.window_size = window_size
        self.ln1  = nn.LayerNorm(dim)
        self.attn = MultiheadSelfAttention(dim, num_heads, rope=use_rope)
        self.ln2  = nn.LayerNorm(dim)
        self.mlp  = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Windowed attention then FFN.

        Args:
            x: (B, N, D) float — per-nucleotide embeddings.

        Returns:
            (B, N, D) float — refined embeddings.
        """

        b, s, d = x.shape

        pad_len  = (self.window_size - s % self.window_size) % self.window_size
        s_padded = s + pad_len

        pad_mask = torch.zeros((b, s_padded), dtype=torch.bool, device=x.device)

        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
            pad_mask[:, s:] = True

        num_windows = s_padded // self.window_size

        x_win_4d    = x.view       (b, num_windows, self.window_size, d)
        pad_mask_4d = pad_mask.view(b, num_windows, self.window_size)

        x_attn_in     = x_win_4d.view   (b * num_windows, self.window_size, d)
        pad_mask_attn = pad_mask_4d.view(b * num_windows, self.window_size)

        x_ln = self.ln1(x_attn_in)
        attn_out = self.attn(x_ln, key_padding_mask=pad_mask_attn)

        x_win_4d = x_win_4d + attn_out.view(b, num_windows, self.window_size, d)
        x = x_win_4d.view(b, s_padded, d)

        if pad_len > 0:
            x = x[:, :s, :]

        x = x + self.mlp(self.ln2(x))

        return x
