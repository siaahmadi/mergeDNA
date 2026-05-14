import torch
import torch.nn.functional as F


def sample_merge_r(N: int, num_blocks: int, window_size: int) -> int:
    sigma = 0.05 * N
    L_target = torch.normal(
        mean=torch.tensor(N / 2.0), std=torch.tensor(sigma)
    ).item()
    L_target = max(0.4 * N, min(0.6 * N, L_target))
    ratio_per_layer = (L_target / N) ** (1.0 / num_blocks)
    r = round(window_size * (1.0 - ratio_per_layer))
    return max(1, min(r, window_size // 2))


def pairwise_cosine_similarity(a, b):
    """Similar to `F.cosine_similarity` but for
    pairwise comparisons.
    
    Works only for 2D tensors."""

    a_norm = F.normalize(a, p=2, dim=1)
    b_norm = F.normalize(b, p=2, dim=1)
    
    return torch.mm(a_norm, b_norm.transpose(0, 1))


class DNASequenceProcessor:
    """
    Handles normalization and tokenization of raw DNA sequences.
    Maps A, C, G, T to integers 0-3, and any unknown character to N (4).
    """
    def __init__(self):
        # Define the 5-token vocabulary
        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}

    def process_single(self, sequence: str) -> torch.Tensor:
        # Normalize to uppercase and map characters to integers
        sequence = sequence.upper()
        indices = [self.vocab.get(char, self.vocab['N']) for char in sequence]
        return torch.tensor(indices, dtype=torch.long)

    def process_batch(self, sequences: list[str]) -> torch.Tensor:
        # Processes a list of strings into a batched tensor
        # Assumes all sequences are of equal length (or pre-padded)
        return torch.stack([self.process_single(seq) for seq in sequences])
