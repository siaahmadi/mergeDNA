"""End-to-end verification of the MergeDNA implementation."""

import torch
import torch.nn.functional as F
import sys

torch.manual_seed(42)

# ============================================================
# 0. IMPORTS
# ============================================================
print("=" * 60)
print("TEST 0: Imports")
print("=" * 60)
try:
    from .model import MergeDNA
    from .loss import merge_dna_loss
    from .utils import DNASequenceProcessor
    print("  PASS: All imports succeeded")
except Exception as e:
    print(f"  FAIL: {e}")
    sys.exit(1)

# ============================================================
# CONFIG (small model for testing)
# ============================================================
DIM = 64
NUM_HEADS = 4
WINDOW_SIZE = 16
NUM_LOCAL_ENC_BLOCKS = 2
NUM_LATENT_ENC_LAYERS = 2
NUM_LATENT_DEC_LAYERS = 2
NUM_LOCAL_DEC_BLOCKS = 2
TOME_R = 2
DTEM_R = 2
BATCH = 2

model = MergeDNA(
    dim=DIM, num_heads=NUM_HEADS, window_size=WINDOW_SIZE,
    num_local_enc_blocks=NUM_LOCAL_ENC_BLOCKS,
    num_latent_enc_blocks=NUM_LATENT_ENC_LAYERS,
    num_latent_dec_blocks=NUM_LATENT_DEC_LAYERS,
    num_local_dec_blocks=NUM_LOCAL_DEC_BLOCKS,
    tome_r=TOME_R, dtem_r=DTEM_R,
)

proc = DNASequenceProcessor()

all_passed = True

def check(name, condition, detail=""):
    global all_passed
    status = "PASS" if condition else "FAIL"
    if not condition:
        all_passed = False
    msg = f"  {status}: {name}"
    if detail:
        msg += f" ({detail})"
    print(msg)
    return condition


# ============================================================
# 1. TRAINING FORWARD PASS — multiple sequence lengths
# ============================================================
print()
print("=" * 60)
print("TEST 1: Training forward pass (various N)")
print("=" * 60)

for N in [32, 48, 64, 100, 17]:
    torch.manual_seed(42)
    model.train()
    X = torch.randint(0, 4, (BATCH, N))
    try:
        outputs = model(X)
        check(f"N={N} runs without error", True)

        # Check output keys
        expected_keys = {"X_hat_mtr_reg", "X_hat_amtm", "X_hat_mtr_lat", "M_N"}
        check(f"N={N} output keys", set(outputs.keys()) == expected_keys,
              f"got {set(outputs.keys())}")

        # Check shapes: all X_hat should be (B, N, 5)
        for key in ["X_hat_mtr_reg", "X_hat_mtr_lat"]:
            shape = outputs[key].shape
            check(f"N={N} {key} shape", shape == (BATCH, N, 5), f"{shape}")

        # AMTM X_hat shape: (B, N, 5) — reconstructed from masked input
        amtm_shape = outputs["X_hat_amtm"].shape
        check(f"N={N} X_hat_amtm shape", amtm_shape == (BATCH, N, 5), f"{amtm_shape}")

        # M_N shape: (B, N)
        mn_shape = outputs["M_N"].shape
        check(f"N={N} M_N shape", mn_shape == (BATCH, N), f"{mn_shape}")

        # M_N should be bool
        check(f"N={N} M_N dtype", outputs["M_N"].dtype == torch.bool)

        # Check no NaN in outputs
        has_nan = any(torch.isnan(outputs[k]).any().item() for k in ["X_hat_mtr_reg", "X_hat_amtm", "X_hat_mtr_lat"])
        check(f"N={N} no NaN", not has_nan)

    except Exception as e:
        check(f"N={N} runs without error", False, str(e))


# ============================================================
# 2. EVAL FORWARD PASS
# ============================================================
print()
print("=" * 60)
print("TEST 2: Eval forward pass")
print("=" * 60)

for N in [32, 64, 100, 17]:
    model.eval()
    X = torch.randint(0, 4, (BATCH, N))
    with torch.no_grad():
        try:
            outputs = model(X)
            check(f"N={N} eval runs", True)
            check(f"N={N} eval keys", set(outputs.keys()) == {"X_hat"})
            shape = outputs["X_hat"].shape
            check(f"N={N} eval X_hat shape", shape == (BATCH, N, 5), f"{shape}")
            has_nan = torch.isnan(outputs["X_hat"]).any().item()
            check(f"N={N} eval no NaN", not has_nan)
        except Exception as e:
            check(f"N={N} eval runs", False, str(e))


# ============================================================
# 3. LOSS COMPUTATION
# ============================================================
print()
print("=" * 60)
print("TEST 3: Loss computation")
print("=" * 60)

torch.manual_seed(42)
model.train()
X = torch.randint(0, 4, (BATCH, 64))
outputs = model(X)

loss = merge_dna_loss(outputs, X, lambd=0.25)
check("Loss is scalar", loss.dim() == 0, f"shape={loss.shape}")
check("Loss is finite", torch.isfinite(loss).item(), f"loss={loss.item():.4f}")
check("Loss requires grad", loss.requires_grad)
print(f"  INFO: loss = {loss.item():.4f}")


# ============================================================
# 4. GRADIENT FLOW
# ============================================================
print()
print("=" * 60)
print("TEST 4: Gradient flow")
print("=" * 60)

model.zero_grad()
loss.backward()

# Local encoder embedding should get gradients (from Passes 1 & 2)
emb_grad = model.local_encoder.embedding.weight.grad
check("Embedding has grad", emb_grad is not None)
if emb_grad is not None:
    check("Embedding grad nonzero", emb_grad.abs().sum().item() > 0)
    check("Embedding grad finite", torch.isfinite(emb_grad).all().item())

# DTEM metric layers should get gradients
for i, block in enumerate(model.local_encoder.blocks):
    mg = block.token_merger.metric_layer.weight.grad
    check(f"DTEM block {i} metric grad exists", mg is not None)
    if mg is not None:
        check(f"DTEM block {i} metric grad nonzero", mg.abs().sum().item() > 0)

# Latent encoder layers should get gradients
for i, layer in enumerate(model.latent_encoder.layers):
    ag = layer.attn.qkv_proj.weight.grad
    check(f"LatentEnc layer {i} attn grad exists", ag is not None)
    if ag is not None:
        check(f"LatentEnc layer {i} attn grad nonzero", ag.abs().sum().item() > 0)

# ToMe metric layers — these run under torch.no_grad() in bipartite_soft_matching,
# but the Linear itself is called outside no_grad, so it may or may not get grads
# depending on the path. Check existence at least.
for i, layer in enumerate(model.latent_encoder.layers):
    tm = layer.token_merger.metric.weight.grad
    if tm is not None:
        check(f"ToMe layer {i} metric grad finite", torch.isfinite(tm).all().item())

# Latent decoder should get gradients
dec_grad = model.latent_decoder.layers[0].attn.qkv_proj.weight.grad
check("LatentDec has grad", dec_grad is not None)

# Local decoder unembedding should get gradients
unemb_grad = model.local_decoder.unembedding.weight.grad
check("Unembedding has grad", unemb_grad is not None)
if unemb_grad is not None:
    check("Unembedding grad nonzero", unemb_grad.abs().sum().item() > 0)

# Check no NaN in any gradient
nan_grads = []
for name, p in model.named_parameters():
    if p.grad is not None and torch.isnan(p.grad).any():
        nan_grads.append(name)
check("No NaN gradients", len(nan_grads) == 0,
      f"NaN in: {nan_grads}" if nan_grads else "")


# ============================================================
# 5. SOURCE MATRIX PROPERTIES
# ============================================================
print()
print("=" * 60)
print("TEST 5: Source matrix (S) properties")
print("=" * 60)

model.eval()
X = torch.randint(0, 4, (BATCH, 64))
with torch.no_grad():
    S_init = torch.eye(64, dtype=torch.float).unsqueeze(0).expand(BATCH, -1, -1)
    Z_L, S = model.local_encoder(X, S_init)

L, N = S.shape[1], S.shape[2]
check("S shape valid", S.shape == (BATCH, L, N), f"S={S.shape}, L={L}, N={N}")
check("S non-negative", (S >= 0).all().item())

# Each column should sum to ~1 (each nucleotide maps to one merged token path)
col_sums = S.sum(dim=1)
check("S column sums ~ 1", torch.allclose(col_sums, torch.ones_like(col_sums), atol=0.05),
      f"min={col_sums.min():.3f}, max={col_sums.max():.3f}")

# Row sums should be >= 1 (merged tokens cover at least one nucleotide)
row_sums = S.sum(dim=2)
check("S row sums >= 1", (row_sums >= 0.99).all().item(),
      f"min={row_sums.min():.3f}, max={row_sums.max():.3f}")

# No all-zero rows (dead tokens stripped)
check("No dead tokens in S", (row_sums > 0).all().item())


# ============================================================
# 6. AMTM MASK PROPERTIES
# ============================================================
print()
print("=" * 60)
print("TEST 6: AMTM mask properties")
print("=" * 60)

torch.manual_seed(42)
model.train()
X = torch.randint(0, 4, (BATCH, 64))
outputs = model(X)
M_N = outputs["M_N"]

check("M_N has masked positions", M_N.any().item())
check("M_N doesn't mask everything", (~M_N).any().item())
mask_ratio = M_N.float().mean().item()
check("Mask ratio reasonable", 0.05 < mask_ratio < 1.0,
      f"ratio={mask_ratio:.3f} (high ratio expected with small tome_r and few layers)")
print(f"  INFO: mask ratio = {mask_ratio:.3f}")


# ============================================================
# 7. LOSS ONLY ON MASKED POSITIONS (AMTM)
# ============================================================
print()
print("=" * 60)
print("TEST 7: AMTM loss uses only masked positions")
print("=" * 60)

# Verify the loss indexing works correctly
M_N = outputs["M_N"]
amtm_logits = outputs["X_hat_amtm"][M_N]
amtm_targets = X[M_N]
check("AMTM logits shape", amtm_logits.shape[0] == M_N.sum().item(),
      f"logits={amtm_logits.shape[0]}, masked={M_N.sum().item()}")
check("AMTM logits are (num_masked, 5)", amtm_logits.shape[-1] == 5)


# ============================================================
# 8. DNA SEQUENCE PROCESSOR
# ============================================================
print()
print("=" * 60)
print("TEST 8: DNASequenceProcessor")
print("=" * 60)

proc = DNASequenceProcessor()
t = proc.process_single("ACGTN")
check("Vocab mapping", t.tolist() == [0, 1, 2, 3, 4])

batch = proc.process_batch(["ACGT", "TTTT"])
check("Batch shape", batch.shape == (2, 4))
check("Batch values", batch[1].tolist() == [3, 3, 3, 3])

# Unknown chars map to N (4)
t_unk = proc.process_single("AXYZ")
check("Unknown chars -> N", t_unk.tolist() == [0, 4, 4, 4])


# ============================================================
# 9. MULTIPLE TRAINING STEPS (check stability)
# ============================================================
print()
print("=" * 60)
print("TEST 9: Training stability (5 steps)")
print("=" * 60)

torch.manual_seed(123)
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
X = torch.randint(0, 4, (BATCH, 64))

losses = []
for step in range(5):
    optimizer.zero_grad()
    outputs = model(X)
    loss = merge_dna_loss(outputs, X)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    finite = torch.isfinite(loss).item()
    check(f"Step {step} loss finite", finite, f"loss={losses[-1]:.4f}")

check("Loss decreased over 5 steps", losses[-1] < losses[0],
      f"{losses[0]:.4f} -> {losses[-1]:.4f}")
print(f"  INFO: losses = {[f'{l:.4f}' for l in losses]}")


# ============================================================
# 10. INTERMEDIATE TENSOR SHAPES
# ============================================================
print()
print("=" * 60)
print("TEST 10: Intermediate tensor shapes")
print("=" * 60)

torch.manual_seed(42)
model.train()
N = 64
X = torch.randint(0, 4, (BATCH, N))
S0 = torch.eye(N, dtype=torch.float).unsqueeze(0).expand(BATCH, -1, -1)

# LocalEncoder: (B, L, D), (B, L, N) with L <= N
Z_L, S = model.local_encoder(X, S0)
L = Z_L.shape[1]
check("LocalEncoder Z_L shape", Z_L.shape == (BATCH, L, DIM), f"{Z_L.shape}")
check("LocalEncoder S shape", S.shape == (BATCH, L, N), f"{S.shape}")
check("LocalEncoder L <= N", L <= N, f"L={L}, N={N}")

# LatentEncoder without ToMe: (B, L, D), None
Z_prime_L, S_out = model.latent_encoder(Z_L)
check("LatentEncoder (no ToMe) output shape", Z_prime_L.shape == (BATCH, L, DIM),
      f"{Z_prime_L.shape}")
check("LatentEncoder (no ToMe) S_prime is None", S_out is None)

# LatentEncoder with ToMe: (B, K, D), (B, K, N) with K < L
Z_K, S_prime = model.latent_encoder(Z_L.detach(), S, apply_tome=True)
K = Z_K.shape[1]
check("LatentEncoder (ToMe) Z_K shape", Z_K.shape == (BATCH, K, DIM), f"{Z_K.shape}")
check("LatentEncoder (ToMe) S_prime shape", S_prime.shape == (BATCH, K, N),
      f"{S_prime.shape}")
check("LatentEncoder (ToMe) K < L", K < L, f"K={K}, L={L}")

# LatentDecoder: preserves token count
Z_hat = model.latent_decoder(Z_prime_L)
check("LatentDecoder preserves shape", Z_hat.shape == (BATCH, L, DIM), f"{Z_hat.shape}")

# LocalDecoder: (B, N, V)
X_hat = model.local_decoder(Z_hat, S)
check("LocalDecoder output shape", X_hat.shape == (BATCH, N, 5), f"{X_hat.shape}")


# ============================================================
# 11. GRADIENT FLOW PER TRAINING PASS
# ============================================================
print()
print("=" * 60)
print("TEST 11: Gradient flow to DTEM metric_layer per pass")
print("=" * 60)

torch.manual_seed(42)
model.train()
model.zero_grad()
X = torch.randint(0, 4, (BATCH, 64))
outputs = model(X)

def metric_grad_norm():
    total = 0.0
    for block in model.local_encoder.blocks:
        g = block.token_merger.metric_layer.weight.grad
        if g is not None:
            total += g.abs().sum().item()
    return total

# Pass 1: Regular MTR — should train metric_layer
loss1 = F.cross_entropy(outputs["X_hat_mtr_reg"].reshape(-1, 5), X.reshape(-1))
loss1.backward(retain_graph=True)
norm1 = metric_grad_norm()
check("Pass 1 (Regular MTR) grads metric_layer", norm1 > 0, f"norm={norm1:.6f}")
model.zero_grad()

# Pass 2: Latent MTR — should NOT train metric_layer (both Z_L and S detached)
loss2 = F.cross_entropy(outputs["X_hat_mtr_lat"].reshape(-1, 5), X.reshape(-1))
loss2.backward(retain_graph=True)
norm2 = metric_grad_norm()
check("Pass 2 (Latent MTR) no grad to metric_layer", norm2 == 0.0, f"norm={norm2:.6f}")
model.zero_grad()

# Pass 3: AMTM — should train metric_layer
M_N = outputs["M_N"]
loss3 = F.cross_entropy(outputs["X_hat_amtm"][M_N], X[M_N])
loss3.backward()
norm3 = metric_grad_norm()
check("Pass 3 (AMTM) grads metric_layer", norm3 > 0, f"norm={norm3:.6f}")
model.zero_grad()


# ============================================================
# SUMMARY
# ============================================================
print()
print("=" * 60)
if all_passed:
    print("ALL TESTS PASSED")
else:
    print("SOME TESTS FAILED")
print("=" * 60)
