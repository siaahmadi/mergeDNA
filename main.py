import torch
from .model import MergeDNA
from .loss import merge_dna_loss
from .utils import DNASequenceProcessor


processor = DNASequenceProcessor()

model = MergeDNA(
    dim=1024,
    num_heads=8,
    window_size=16,
    num_local_enc_blocks=4,
    num_latent_enc_blocks=20,
    num_latent_dec_blocks=4,
    num_local_dec_blocks=2,
    tome_r=60,
    dtem_r=2,
)

sequences = [
    "ACGTACGTACGTACGTACGTACGTACGTACGT",
    "TTTTAAAACCCCGGGGTTTTAAAACCCCGGGG",
]

X = processor.process_batch(sequences)

# Training step
model.train()
outputs = model(X)
loss = merge_dna_loss(outputs, X, lambd=0.25)

loss.backward()
print(f"Training loss: {loss.item():.4f}")

# Inference
model.eval()
with torch.no_grad():
    outputs = model(X)
    predictions = outputs["X_hat"].argmax(dim=-1)

vocab_inv = {0: "A", 1: "C", 2: "G", 3: "T", 4: "N"}
for i, seq in enumerate(sequences):
    pred = "".join(vocab_inv[t.item()] for t in predictions[i])
    print(f"Input:      {seq}")
    print(f"Predicted:  {pred}")
    print()
