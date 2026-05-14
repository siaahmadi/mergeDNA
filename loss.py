import torch
import torch.nn.functional as F


def merge_dna_loss(outputs: dict, X: torch.Tensor, lambd: float = 0.25) -> torch.Tensor:

    # Regular MTR: cross-entropy over all nucleotides
    L_mtr_reg = F.cross_entropy(
        outputs["X_hat_mtr_reg"].reshape(-1, 5),
        X.reshape(-1)
    )

    # Latent MTR: cross-entropy over all nucleotides
    L_mtr_lat = F.cross_entropy(
        outputs["X_hat_mtr_lat"].reshape(-1, 5),
        X.reshape(-1)
    )

    # AMTM: cross-entropy only over masked nucleotides
    M_N = outputs["M_N"]
    masked_logits = outputs["X_hat_amtm"][M_N]
    masked_targets = X[M_N]
    if masked_logits.numel() > 0:
        L_amtm = F.cross_entropy(masked_logits, masked_targets)
    else:
        L_amtm = torch.tensor(0.0, device=X.device, requires_grad=True)

    return L_mtr_reg + lambd * L_mtr_lat + L_amtm
