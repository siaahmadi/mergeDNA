import torch
from torch import nn

from .modules import LocalEncoder, LatentEncoder, LatentDecoder, LocalDecoder


class MergeDNA(nn.Module):
    """MergeDNA: masked token reconstruction for learning DNA tokenizations.

    Learns a variable-length tokenization of DNA sequences by progressively
    merging nucleotide embeddings through local windowed attention (DTEM) and
    global attention (ToMe), then reconstructing the original sequence.

    Architecture (four modules, applied sequentially)::

        LocalEncoder:  X   (B, N)    -> Z_L (B, L, D),  S (B, L, N)
        LatentEncoder: Z_L (B, L, D) -> Z'  (B, L, D)  [or (B, K, D) with ToMe]
        LatentDecoder: Z'  (B, L, D) -> Z^  (B, L, D)
        LocalDecoder:  Z^  (B, L, D) -> X^  (B, N, 5)

    Training uses three forward passes with a combined loss:

    Pass 1 — Regular MTR: full pipeline, CE loss over all N positions.
        Trains all parameters (theta).
    Pass 2 — Latent MTR: re-encodes Z_L (detached) through LatentEncoder
        with ToMe merging enabled, unmerges via S'^T @ Z_K, decodes.
        CE over all N positions, weighted by lambda. Trains theta \\ {phi}
        (excludes local encoder).
    Pass 3 — AMTM: masks positions adaptively (biased toward tokens that
        absorbed fewer nucleotides), re-runs the full pipeline on the
        masked input, CE only on masked positions. Trains all parameters.

    Total loss: L_mtr_reg + lambda * L_mtr_lat + L_amtm

    Eval: single forward pass (Pass 1 without ToMe), returns logits (B, N, 5).

    Args:
        dim: Embedding dimension D.
        num_heads: Attention heads in all transformer blocks.
        window_size: Local attention window size for encoder/decoder.
        num_local_enc_blocks: Number of TokenMergingTransformerBlocks in LocalEncoder.
        num_latent_enc_blocks: Number of LatentBlocks in LatentEncoder.
        num_latent_dec_blocks: Number of LatentBlocks in LatentDecoder.
        num_local_dec_blocks: Number of LocalDecoderBlocks in LocalDecoder.
        tome_r: Tokens to merge per ToMe step in LatentEncoder (None = no merge).
        dtem_r: Default tokens to merge per DTEM step per window (overridden
            by Gaussian sampling during training).
        feat_dim: DTEM metric projection dimension (default: dim // 8, min 32).
        k2: Number of top merge candidates per source token in DTEM.
        tau1, tau2: Temperature parameters for DTEM's differentiable top-k.
        use_rope: Whether to use rotary position embeddings.
    """

    def __init__(
            self, dim: int = 1024, num_heads: int = 8, window_size: int = 16,
            num_local_enc_blocks : int = 4, num_latent_enc_blocks: int = 20,
            num_latent_dec_blocks: int = 4, num_local_dec_blocks : int = 2,
            tome_r: int = None, dtem_r: int = 2, # type: ignore
            feat_dim: int = None, k2: int = 3, # type: ignore
            tau1: float = 0.1, tau2: float = 0.1,
            use_rope: bool = False):

        super().__init__()

        self.local_encoder  = LocalEncoder (
            dim, num_heads=num_heads, num_blocks=num_local_enc_blocks,
            window_size=window_size, dtem_r=dtem_r,
            feat_dim=feat_dim, k2=k2, tau1=tau1, tau2=tau2,
            use_rope=use_rope
        )
        self.latent_encoder = LatentEncoder(
            dim, num_heads=num_heads, num_layers=num_latent_enc_blocks,
            tome_r=tome_r, use_rope=use_rope
        )
        self.latent_decoder = LatentDecoder(
            dim, num_heads=num_heads, num_layers=num_latent_dec_blocks,
            use_rope=use_rope
        )
        self.local_decoder  = LocalDecoder (
            dim, vocab_size=5, num_heads=num_heads,
            num_blocks=num_local_dec_blocks, window_size=window_size,
            use_rope=use_rope
        )

    def _compute_adaptive_mask(self, S_prime: torch.Tensor) -> torch.Tensor:
        """Sample an adaptive mask biased toward under-merged nucleotides.

        Nucleotides that were merged into larger groups (high group size g)
        are less likely to be masked; those in smaller groups are masked
        more often, forcing the model to reconstruct the harder cases.

        Sampling probability: P(mask nuc j) proportional to 1 / g_j^2,
        where g_j is the size of the group that nucleotide j belongs to.
        Exactly K positions are sampled (K = number of latent tokens).

        Args:
            S_prime: (B, K, N) float — composed source matrix mapping
                latent tokens to original nucleotides.

        Returns:
            (B, N) bool — True for masked positions.
        """
        
        B, K, N = S_prime.shape

        g = S_prime.sum(dim=-1).clamp(min=1.0)

        group_for_nuc = S_prime.argmax(dim=1)
        g_per_nuc = g.gather(1, group_for_nuc)

        P_N = 1.0 / (g_per_nuc ** 2)
        P_N_sum = P_N.sum(dim=-1, keepdim=True)
        P_N = P_N / P_N_sum.clamp(min=torch.finfo(P_N.dtype).eps)

        K_mask = min(K, N)
        if K_mask == 0:
            return torch.zeros(B, N, device=S_prime.device, dtype=torch.bool)
        sampled = torch.multinomial(P_N, K_mask, replacement=False)

        M_N = torch.zeros(B, N, device=S_prime.device, dtype=torch.bool)
        M_N.scatter_(1, sampled, True)

        return M_N

    def forward(self, X: torch.Tensor) -> dict:
        """Run the MergeDNA forward pass.

        In training mode, executes three passes and returns all
        reconstruction logits plus the adaptive mask. In eval mode,
        executes a single pass and returns logits.

        Args:
            X: (B, N) int64 — nucleotide indices in {0..4}.

        Returns:
            dict with keys:
                Training: "X_hat_mtr_reg" (B, N, 5), "X_hat_mtr_lat" (B, N, 5),
                    "X_hat_amtm" (B, N, 5), "M_N" (B, N) bool.
                Eval: "X_hat" (B, N, 5).
        """

        B, N = X.shape
        S0 = torch.eye(N, device=X.device, dtype=torch.float).unsqueeze(0).expand(B, -1, -1)  # (B, N, N)

        if self.training:
            # ==========================================
            # PASS 1: REGULAR MTR (Full Gradient)
            # ==========================================
            Z_L, S       = self.local_encoder (X, S0)              # (B, L, D), (B, L, N)
            Z_prime_L, _ = self.latent_encoder(Z_L)                # (B, L, D), None
            Z_hat_L      = self.latent_decoder(Z_prime_L)          # (B, L, D)
            X_hat_MTR    = self.local_decoder (Z_hat_L, S)         # (B, N, V)

            # ==========================================
            # PASS 2: LATENT MTR (Detach, ToMe, Unmerge)
            # ==========================================
            Z_K, S_prime  = self.latent_encoder(Z_L.detach(), S.detach(), apply_tome=True)  # (B, K, D), (B, K, N)

            Z_bar_L    = torch.bmm(S_prime.transpose(1, 2), Z_K)   # (B, N, D)
            Z_hat_lat  = self.latent_decoder(Z_bar_L)              # (B, N, D)
            X_hat_lat  = self.local_decoder (Z_hat_lat, S0)        # (B, N, V)

            # ==========================================
            # PASS 3: AMTM (Adaptive Mask, Re-encode)
            # ==========================================
            M_N = self._compute_adaptive_mask(S_prime)             # (B, N)

            X_masked = X.clone()                                   # (B, N)
            X_masked[M_N] = 4

            Z_L_masked, S_masked = self.local_encoder (X_masked, S0)   # (B, L', D), (B, L', N)
            Z_lat_amtm, _        = self.latent_encoder(Z_L_masked)     # (B, L', D), None
            Z_hat_amtm           = self.latent_decoder(Z_lat_amtm)     # (B, L', D)
            X_hat_amtm           = self.local_decoder (Z_hat_amtm, S_masked)  # (B, N, V)

            return {
                "X_hat_mtr_reg": X_hat_MTR,
                "X_hat_mtr_lat": X_hat_lat,
                "X_hat_amtm": X_hat_amtm,
                "M_N": M_N,
            }
        else:
            # ==========================================
            # EVALUATION MODE
            # ==========================================
            Z_L  , S = self.local_encoder (X, S0)    # (B, L, D), (B, L, N)
            Z_lat, _ = self.latent_encoder(Z_L)      # (B, L, D), None
            Z_hat    = self.latent_decoder(Z_lat)    # (B, L, D)
            X_hat    = self.local_decoder (Z_hat, S) # (B, N, V)

            return {"X_hat": X_hat}
