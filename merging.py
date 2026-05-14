import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .external.tome.merge import bipartite_soft_matching, merge_wavg, merge_source


class ToMeMerger(nn.Module):
    """Token Merging (ToMe) via bipartite soft matching.

    Projects tokens through a learned metric, then uses ToMe's bipartite
    soft matching to greedily pair the r most similar token pairs and
    merge them via weighted averaging. Tracks provenance through a
    source matrix S and accumulates token sizes for weighted merging.

    Used inside LatentBlock for the latent encoder's global merging
    (Pass 2 only).

    Args:
        dim: Input token dimension D.
        r: Number of tokens to remove per merge step (None = no merge).
    """

    def __init__(self, dim: int, r: int = None): # type: ignore
        super().__init__()
        self.r = r
        self.metric = nn.Linear(dim, dim)

    def forward(
            self, x: torch.Tensor,
            S: torch.Tensor = None, # type: ignore
            size: torch.Tensor = None, # type: ignore
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Merge the r most similar token pairs.

        Args:
            x:    (B, L, D) float — token embeddings.
            S:    (B, L, D) float or None — source tracking matrix.
            size: (B, L) float or None — token sizes for weighted averaging.

        Returns:
            x:    (B, L-r, D) float — merged embeddings.
            S:    (B, L-r, D) float — updated source matrix.
            size: (B, L-r) float — updated token sizes.
        """

        metric = self.metric(x)
        merge, _ = bipartite_soft_matching(metric, r=self.r, class_token=False)
        S = merge_source(merge, x, S)
        x, size = merge_wavg(merge, x, size)
        return x, S, size


class DTEMMerger(nn.Module):
    """Decoupled Token Embedding Merging within local windows.

    Implements DTEM-style merging adapted for MergeDNA's local encoder.
    Tokens are split into a bipartite partition (even/odd indices within
    each window), scored via cosine similarity of a learned decoupled
    metric projection, then merged using differentiable soft grouping.

    Training path (differentiable):
        1. Project tokens through metric_layer (detached input) to get
           merge similarity scores.
        2. Mask padding tokens in scores (-inf).
        3. Apply iterative relaxed top-k selection (temperatures tau1,
           tau2) to produce soft assignment matrix.
        4. Weighted-average merge: odd tokens absorb even tokens
           according to the soft assignment.
        5. Sort by weight (descending), keep top (ws - r) tokens.
        6. Build local source matrix S_local tracking which window
           positions each output token covers.

    Eval path (hard assignment):
        Uses ToMe-style greedy bipartite matching — each even token is
        assigned to its most similar odd token, the top-r pairs are
        merged via weighted average, remaining tokens are kept.

    Args:
        dim: Input token dimension D.
        r: Default tokens to remove per window per merge step.
        feat_dim: Metric projection dimension (default: max(dim // 8, 32)).
        k2: Number of candidate targets per source token in scoring.
        tau1: Temperature for score scaling before top-k selection.
        tau2: Temperature for the relaxed softmax in iterative top-k.
    """

    def __init__(self, dim: int, r: int = 2, feat_dim: int = None, # type: ignore
                 k2: int = 3, tau1: float = 0.1, tau2: float = 0.1):
        super().__init__()
        if feat_dim is None:
            feat_dim = max(dim // 8, 32)
        self.r = r
        self.k2 = k2
        self.tau1 = tau1
        self.tau2 = tau2
        self.metric_layer = nn.Linear(dim, feat_dim)

    def _select(self, scores, k):
        EPSILON = torch.finfo(torch.float32).eps
        scores = scores.float()

        # Keep only top-k2 candidates per source token
        _idx = scores.argsort(dim=-1, descending=True)[..., :self.k2]
        _x = scores.gather(dim=-1, index=_idx)
        _x = _x / self.tau1

        BW, N, M = _x.shape
        khot = torch.zeros_like(_x)
        for _ in range(k):
            onehot_approx = F.softmax(
                _x.reshape(BW, -1) / self.tau2, dim=-1
            ).reshape(BW, N, M)
            khot = khot + onehot_approx
            khot_mask = torch.clamp(
                1 - onehot_approx.sum(dim=-1, keepdim=True), min=EPSILON
            )
            _x = _x + torch.log(khot_mask)

        tmp = torch.clamp(khot.sum(dim=-1, keepdim=True).detach() - 1, min=0.0) + 1.0
        nkhot = khot / tmp

        assign = torch.zeros_like(scores).scatter_reduce(
            -1, _idx, nkhot, reduce='sum'
        )
        return assign

    def _merge_train(self, x, pad_mask, r):
        # x: (BW, ws, D), pad_mask: (BW, ws) bool (True=padding)
        BW, ws, D = x.shape

        metric = self.metric_layer(x.detach())
        metric = metric / metric.norm(dim=-1, keepdim=True)

        r = min(r, ws // 2)
        if r <= 0:
            S_local = torch.eye(ws, device=x.device, dtype=x.dtype)
            S_local = S_local.unsqueeze(0).expand(BW, -1, -1)
            return x, S_local

        # Bipartite split (no CLS token)
        xa, xb = x[..., 0::2, :], x[..., 1::2, :]
        ma, mb = metric[..., 0::2, :], metric[..., 1::2, :]
        pad_a, pad_b = pad_mask[..., 0::2], pad_mask[..., 1::2]
        len_a, len_b = xa.shape[1], xb.shape[1]

        wa = torch.ones(BW, len_a, device=x.device, dtype=x.dtype)
        wb = torch.ones(BW, len_b, device=x.device, dtype=x.dtype)
        wa[pad_a] = 0.0
        wb[pad_b] = 0.0

        scores = ma @ mb.transpose(-1, -2)

        # Mask out padding token scores
        scores = scores.masked_fill(pad_a.unsqueeze(-1), -math.inf)
        scores = scores.masked_fill(pad_b.unsqueeze(-2), -math.inf)

        assign = self._select(scores, k=r)
        assign = assign.masked_fill(pad_a.unsqueeze(-1), 0.0)
        assign = assign.masked_fill(pad_b.unsqueeze(-2), 0.0)

        # Build source tracking matrices
        # source_a[i, 2*i] = 1, source_b[j, 2*j+1] = 1
        source_a = torch.zeros(BW, len_a, ws, device=x.device, dtype=x.dtype)
        source_b = torch.zeros(BW, len_b, ws, device=x.device, dtype=x.dtype)
        idx_a = torch.arange(len_a, device=x.device)
        idx_b = torch.arange(len_b, device=x.device)
        source_a[:, idx_a, idx_a * 2] = 1.0
        source_b[:, idx_b, idx_b * 2 + 1] = 1.0

        # Weighted merge
        assign_t = assign.transpose(-1, -2)
        xb = wb.unsqueeze(-1) * xb + assign_t @ (wa.unsqueeze(-1) * xa)
        wb_new = wb + (assign_t @ wa.unsqueeze(-1)).squeeze(-1)

        # Update source_b to reflect the weighted average
        source_b = (
            wb.unsqueeze(-1) * source_b
            + assign_t @ (wa.unsqueeze(-1) * source_a)
        )

        # Clip wa for fully-merged a-tokens
        tmp = 1 - assign.sum(dim=-1)
        wa = wa * (tmp + (torch.clamp(tmp, min=0.0, max=1.0) - tmp).detach())

        # Normalize xb and source_b by the new weight
        safe_wb = wb_new.clamp(min=torch.finfo(x.dtype).eps)
        xb = xb / safe_wb.unsqueeze(-1)
        source_b = source_b / safe_wb.unsqueeze(-1)

        # Zero out source rows for padding a-tokens
        source_a[pad_a] = 0.0

        # Concatenate a and b sets
        w = torch.cat([wa, wb_new], dim=-1)
        nx = torch.cat([xa, xb], dim=1)
        source = torch.cat([source_a, source_b], dim=1)

        # Sort by importance (descending weight)
        nidxs = w.argsort(dim=-1, descending=True)
        w = w.gather(dim=-1, index=nidxs)
        nx = nx.gather(dim=-2, index=nidxs.unsqueeze(-1).expand_as(nx))
        source = source.gather(dim=-2, index=nidxs.unsqueeze(-1).expand_as(source))

        # Keep top (ws - r) tokens
        keep = ws - r
        nx = nx[:, :keep, :]
        S_local = source[:, :keep, :]

        return nx, S_local

    def _merge_eval(self, x, pad_mask, r):
        # x: (BW, ws, D), pad_mask: (BW, ws) bool
        BW, ws, D = x.shape

        metric = self.metric_layer(x)
        metric = metric / metric.norm(dim=-1, keepdim=True)
        # Prevent NaN from padding tokens with zero embeddings
        metric = metric.nan_to_num(0.0)

        r = min(r, ws // 2)
        if r <= 0:
            S_local = torch.eye(ws, device=x.device, dtype=x.dtype)
            S_local = S_local.unsqueeze(0).expand(BW, -1, -1)
            return x, S_local

        with torch.no_grad():
            a, b = metric[..., ::2, :], metric[..., 1::2, :]
            pad_a, pad_b = pad_mask[..., ::2], pad_mask[..., 1::2]

            scores = a @ b.transpose(-1, -2)
            scores = scores.masked_fill(pad_a.unsqueeze(-1), -math.inf)
            scores = scores.masked_fill(pad_b.unsqueeze(-2), -math.inf)

            node_max, node_idx = scores.max(dim=-1)
            edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

            unm_idx = edge_idx[..., r:, :]
            src_idx = edge_idx[..., :r, :]
            dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

        def merge(t: torch.Tensor, mode="mean") -> torch.Tensor:
            src, dst = t[..., ::2, :], t[..., 1::2, :]
            n, t1, c = src.shape
            unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
            src_sel = src.gather(dim=-2, index=src_idx.expand(n, r, c))
            dst = dst.scatter_reduce(
                -2, dst_idx.expand(n, r, c), src_sel, reduce=mode
            )
            return torch.cat([unm, dst], dim=1)

        # Weighted average merge
        size = torch.ones(BW, ws, 1, device=x.device, dtype=x.dtype)
        size[pad_mask] = 0.0

        x_merged = merge(x * size, mode="sum")
        size_merged = merge(size, mode="sum")
        safe_size = size_merged.clamp(min=torch.finfo(x.dtype).eps)
        x_merged = x_merged / safe_size

        # Source: apply merge to identity source
        source = torch.eye(ws, device=x.device, dtype=x.dtype)
        source = source.unsqueeze(0).expand(BW, -1, -1)
        # amax gives binary (0/1) source tracking, vs _merge_train's
        # normalized fractional weights. Both compose correctly with S.
        S_local = merge(source, mode="amax")

        return x_merged, S_local

    def forward(self, x_win_4d: torch.Tensor, pad_mask_4d: torch.Tensor,
                r: int = None) -> tuple[torch.Tensor, torch.Tensor]: # type: ignore
        """Merge tokens within each window.

        Args:
            x_win_4d:    (B, W, ws, D) float — tokens grouped by window.
            pad_mask_4d: (B, W, ws) bool — True for padding positions.
            r:           int or None — merge rate override.

        Returns:
            x_out: (B, W, ws', D) float — merged tokens, ws' = ws - r.
            S_out: (B, W, ws', ws) float — local source matrix per window.
        """
        
        B, W, ws, D = x_win_4d.shape
        r = r if r is not None else self.r

        x = x_win_4d.reshape(B * W, ws, D)
        pad_mask = pad_mask_4d.reshape(B * W, ws)

        if self.training:
            x_merged, S_local = self._merge_train(x, pad_mask, r)
        else:
            x_merged, S_local = self._merge_eval(x, pad_mask, r)

        ws_new = x_merged.shape[1]
        x_out = x_merged.reshape(B, W, ws_new, D)
        S_out = S_local.reshape(B, W, ws_new, ws)
        return x_out, S_out

