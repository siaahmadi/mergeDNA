import torch
from torch import nn

from .layers import TokenMergingTransformerBlock, LatentBlock, LocalDecoderBlock
from .merging import DTEMMerger, ToMeMerger
from .utils import sample_merge_r


class LocalEncoder(nn.Module):
    """Learnable DNA tokenizer with local windowed attention.

    Embeds nucleotide indices into D-dimensional vectors, then applies a
    stack of TokenMergingTransformerBlocks. Each block performs windowed
    self-attention (with proportional attention bias log(m) for merged
    tokens) followed by DTEM-based token merging that physically reduces
    the sequence length within each window.

    The merge rate r per block is sampled from a Gaussian during training
    (targeting ~50% total reduction across all blocks) and fixed at
    dtem_r during eval. This prevents the model from overfitting to a
    single compression ratio.

    Tracks provenance via the source matrix S: a (B, L, N) matrix where
    S[b, i, j] indicates how much original nucleotide j contributes to
    merged token i. Initialized as I_N and updated through each merge.

    Args:
        dim: Embedding / hidden dimension D.
        num_heads: Attention heads per block.
        num_blocks: Number of TokenMergingTransformerBlocks.
        window_size: Tokens per local attention window.
        dtem_r: Default merge rate (tokens removed per window per block).
        feat_dim: DTEM metric projection dimension.
        k2: Top-k candidates per source token in DTEM scoring.
        tau1, tau2: DTEM differentiable top-k temperatures.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(
            self, dim: int,
            num_heads: int = 8,
            num_blocks: int = 4,
            window_size: int = 16,
            dtem_r: int = 2,
            feat_dim: int = None, # type: ignore
            k2: int = 3,
            tau1: float = 0.1,
            tau2: float = 0.1,
            use_rope: bool = False,
            ):

        super().__init__()

        self.window_size = window_size
        self.num_blocks  = num_blocks
        self.default_r   = dtem_r
        self.embedding   = nn.Embedding(num_embeddings=5, embedding_dim=dim)

        self.blocks = nn.ModuleList([
            TokenMergingTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                token_merger=DTEMMerger(
                    dim, r=dtem_r, feat_dim=feat_dim, k2=k2, tau1=tau1, tau2=tau2
                ),
                use_rope=use_rope
            ) for _ in range(num_blocks)
        ])

    def forward(
            self, x: torch.Tensor, S: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed and progressively merge a nucleotide sequence.

        Args:
            x: (B, N) int64 — nucleotide indices in {0..4}.
            S: (B, N, N) float — initial source matrix (identity).

        Returns:
            Z_L: (B, L, D) float — merged token embeddings, L <= N.
            S:   (B, L, N) float — updated source matrix.
        """
        
        batch_size, seq_len = x.shape
        x = self.embedding(x)

        if self.training:
            r = sample_merge_r(seq_len, self.num_blocks, self.window_size)
        else:
            r = self.default_r

        for block in self.blocks:
            x, S = block(x, S, r=r)

        return x, S


class LatentEncoder(nn.Module):
    """Global self-attention encoder with optional ToMe merging.

    Applies a stack of LatentBlocks (full-sequence self-attention, no
    windowing) to refine the token representations from LocalEncoder.

    When apply_tome=True (Pass 2 only), each block's ToMeMerger performs
    bipartite soft matching to further reduce the token count. The merged
    source matrix S' = S_tome @ S maps the K remaining latent tokens
    back to the original N nucleotides, enabling unmerging for the
    latent MTR reconstruction loss.

    When apply_tome=False (Passes 1 and 3), the encoder acts as a
    standard transformer — no merging, no source tracking.

    Args:
        dim: Hidden dimension D.
        num_heads: Attention heads per LatentBlock.
        num_layers: Number of LatentBlocks.
        tome_r: Tokens to merge per ToMe step (None = no merging).
        use_rope: Enable rotary position embeddings.
    """

    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 4,
                 tome_r: int = None, use_rope: bool = False): # type: ignore

        super().__init__()

        self.layers = nn.ModuleList([
            LatentBlock(
                dim,
                num_heads,
                token_merger=ToMeMerger(dim, r=tome_r),
                use_rope=use_rope
            )
            for _ in range(num_layers)
        ])

    def forward(
            self,
            x: torch.Tensor,
            S: torch.Tensor = None, # type: ignore
            apply_tome: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode tokens with optional ToMe merging.

        Args:
            x: (B, L, D) float — token embeddings from LocalEncoder.
            S: (B, L, N) float or None — source matrix (needed only when
                apply_tome=True, to compose S' = S_tome @ S).
            apply_tome: If True, enable ToMe merging in each block.

        Returns:
            x:       (B, L, D) or (B, K, D) float — encoded tokens.
            S_prime: (B, K, N) float or None — composed source matrix
                (only when apply_tome=True; None otherwise).
        """

        S_accumulated = None
        size = None

        for layer in self.layers:
            x, S_accumulated, size = layer(x, apply_tome=apply_tome, S=S_accumulated, size=size)

        S_prime = None
        if apply_tome and S_accumulated is not None and S is not None:
            S_prime = torch.bmm(S_accumulated, S)

        return x, S_prime


class LatentDecoder(nn.Module):
    """Global self-attention decoder (no merging).

    Applies a stack of LatentBlocks with full-sequence self-attention to
    transform latent representations back toward the embedding space.
    No token merging is performed — the token count is preserved.

    Args:
        dim: Hidden dimension D.
        num_heads: Attention heads per LatentBlock.
        num_layers: Number of LatentBlocks.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 2, use_rope: bool = False):

        super().__init__()

        self.layers = nn.ModuleList([
            LatentBlock(dim, num_heads, token_merger=None, use_rope=use_rope)
            for _ in range(num_layers)
        ])

    def forward(self, Z_hat: torch.Tensor) -> torch.Tensor:
        """Decode latent token representations.

        Args:
            Z_hat: (B, L, D) float — latent token representations.

        Returns:
            (B, L, D) float — decoded token representations.
        """

        x = Z_hat
        for layer in self.layers:
            x, _, _ = layer(x)

        return x


class LocalDecoder(nn.Module):
    """Reconstructs per-nucleotide logits from merged token representations.

    First unmerges tokens back to the original sequence length via the
    source matrix: Z_bar = S^T @ Z_hat, producing one D-dimensional
    vector per nucleotide. Then refines through a stack of windowed
    self-attention blocks (same window structure as LocalEncoder, but
    without merging). Finally projects to vocabulary logits via a
    linear unembedding layer.

    Args:
        dim: Hidden dimension D.
        vocab_size: Output vocabulary size (5: A, C, G, T, N).
        num_heads: Attention heads per LocalDecoderBlock.
        num_blocks: Number of LocalDecoderBlocks.
        window_size: Tokens per local attention window.
        use_rope: Enable rotary position embeddings.
    """

    def __init__(self, dim: int, vocab_size: int = 5, num_heads: int = 8,
                 num_blocks: int = 2, window_size: int = 16, use_rope: bool = False):

        super().__init__()

        self.blocks = nn.ModuleList([
            LocalDecoderBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                use_rope=use_rope
            )
            for _ in range(num_blocks)
        ])

        self.unembedding = nn.Linear(dim, vocab_size)

    def forward(self, Z_hat: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Unmerge, refine, and project to vocabulary logits.

        Args:
            Z_hat: (B, L, D) float — decoded token representations.
            S:     (B, L, N) float — source matrix from LocalEncoder.

        Returns:
            (B, N, 5) float — per-nucleotide logits over {A, C, G, T, N}.
        """

        Z_bar = torch.bmm(S.transpose(1, 2), Z_hat)

        Z_tilde = Z_bar
        for block in self.blocks:
            Z_tilde = block(Z_tilde)

        return self.unembedding(Z_tilde)
