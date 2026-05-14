"""Basic pre-training script for MergeDNA using Genomic Benchmarks data.

Usage:
    # CPU smoke test (~1-2 min)
    python -m code.train --epochs 2 --batch_size 8 --dim 64

    # GPU training
    python -m code.train --device cuda --epochs 10 --batch_size 32

Requires: pip install genomic-benchmarks
"""

import argparse
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .model import MergeDNA
from .loss import merge_dna_loss
from .utils import DNASequenceProcessor


class DNADataset(Dataset):
    def __init__(self, sequences: list[str], max_len: int):
        processor = DNASequenceProcessor()
        self.tensors = []
        for seq in sequences:
            if len(seq) >= max_len:
                t = processor.process_single(seq[:max_len])
                self.tensors.append(t)

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx]


def load_sequences(dataset_name: str) -> list[str]:
    try:
        from genomic_benchmarks.dataset_getters.pytorch_datasets import get_dataset
    except ImportError:
        raise RuntimeError(
            "genomic-benchmarks is not installed. Install it with:\n"
            "  pip install genomic-benchmarks"
        )

    train_ds = get_dataset(dataset_name, split="train")
    test_ds = get_dataset(dataset_name, split="test")

    sequences = []
    for ds in [train_ds, test_ds]:
        for seq, _label in ds:
            sequences.append(seq)

    return sequences


def evaluate(model, dataloader, device, mask_ratio=0.15):
    """Masked reconstruction evaluation.

    Randomly masks `mask_ratio` of non-N positions (replaces with N=4),
    runs the model, and measures how accurately it reconstructs the
    original nucleotides at masked positions.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_masked = 0

    with torch.no_grad():
        for X in dataloader:
            X = X.to(device)

            # Mask non-N positions
            maskable = X != 4
            mask_probs = torch.zeros_like(X, dtype=torch.float)
            mask_probs[maskable] = mask_ratio
            mask = torch.bernoulli(mask_probs).bool()

            X_masked = X.clone()
            X_masked[mask] = 4

            outputs = model(X_masked)
            logits = outputs["X_hat"]

            # Loss and accuracy only on masked positions
            if mask.sum() > 0:
                masked_logits = logits[mask]
                masked_targets = X[mask]
                loss = F.cross_entropy(masked_logits, masked_targets)
                total_loss += loss.item() * mask.sum().item()
                total_correct += (masked_logits.argmax(dim=-1) == masked_targets).sum().item()
                total_masked += mask.sum().item()

    avg_loss = total_loss / max(total_masked, 1)
    accuracy = total_correct / max(total_masked, 1)
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="MergeDNA pre-training")
    parser.add_argument("--dataset", default="dummy_mouse_enhancers_ensembl")
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--num_local_enc_blocks", type=int, default=2)
    parser.add_argument("--num_latent_enc_blocks", type=int, default=4)
    parser.add_argument("--num_latent_dec_blocks", type=int, default=2)
    parser.add_argument("--num_local_dec_blocks", type=int, default=1)
    parser.add_argument("--tome_r", type=int, default=2)
    parser.add_argument("--dtem_r", type=int, default=2)
    parser.add_argument("--lambd", type=float, default=0.25)
    parser.add_argument("--mask_ratio", type=float, default=0.15)
    parser.add_argument("--use_rope", action="store_true", default=True)
    parser.add_argument("--no_rope", action="store_false", dest="use_rope")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    print(f"Loading dataset: {args.dataset}")
    sequences = load_sequences(args.dataset)
    print(f"  Total sequences: {len(sequences)}")

    dataset = DNADataset(sequences, args.max_len)
    print(f"  After truncation to {args.max_len}bp: {len(dataset)} sequences")

    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_eval = n_total - n_train
    train_set, eval_set = torch.utils.data.random_split(
        dataset, [n_train, n_eval],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False)
    print(f"  Train: {n_train}, Eval: {n_eval}")

    model = MergeDNA(
        dim=args.dim,
        num_heads=args.num_heads,
        window_size=args.window_size,
        num_local_enc_blocks=args.num_local_enc_blocks,
        num_latent_enc_blocks=args.num_latent_enc_blocks,
        num_latent_dec_blocks=args.num_latent_dec_blocks,
        num_local_dec_blocks=args.num_local_dec_blocks,
        tome_r=args.tome_r,
        dtem_r=args.dtem_r,
        use_rope=args.use_rope,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    eval_loss, eval_acc = evaluate(model, eval_loader, device, args.mask_ratio)
    print(f"\n[Epoch 0] Eval loss: {eval_loss:.4f}, Accuracy: {eval_acc:.4f}")

    loss_history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, X in enumerate(train_loader, 1):
            X = X.to(device)
            outputs = model(X)
            loss = merge_dna_loss(outputs, X, lambd=args.lambd)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loss_history.append(loss.item())

            if step % args.log_every == 0:
                avg = epoch_loss / step
                print(f"  [Epoch {epoch}, Step {step}] loss: {loss.item():.4f} (avg: {avg:.4f})")

        elapsed = time.time() - t0
        avg_train_loss = epoch_loss / step
        eval_loss, eval_acc = evaluate(model, eval_loader, device, args.mask_ratio)

        print(
            f"[Epoch {epoch}] Train loss: {avg_train_loss:.4f}, "
            f"Eval loss: {eval_loss:.4f}, Accuracy: {eval_acc:.4f}, "
            f"Time: {elapsed:.1f}s"
        )

    print("\n--- Summary ---")
    if len(loss_history) >= 2:
        first = sum(loss_history[:5]) / min(5, len(loss_history))
        last = sum(loss_history[-5:]) / min(5, len(loss_history))
        decreased = last < first
        print(f"First 5-step avg loss: {first:.4f}")
        print(f"Last  5-step avg loss: {last:.4f}")
        print(f"Loss decreased: {decreased}")
    else:
        print("Not enough steps to determine trend.")


if __name__ == "__main__":
    main()
