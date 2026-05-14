# MergeDNA

Implementation of [MergeDNA](https://arxiv.org/abs/2501.00880): a self-supervised DNA foundation model that learns variable-length tokenizations through progressive token merging.

## Summary of MergeDNA paper

There are three key challenges in DNA modeling compared to natural language modeling:

1. Information density varies widely across DNA.
2. There are no inherent word boundaries.
3. Sequences are extremely long and contain long-range dependencies.

Previous research has focused either on learned tokenizers to address the first two challenges or on adaptive losses to address the third. MergeDNA combines these approaches to address all three challenges. Specifically, the model is trained to learn two complementary tasks:

1. learning to merge low-information bases, and
2. learning to predict high-information tokens.

## Implementation details

### Architecture

```
Input (B, N)  -->  LocalEncoder  -->  LatentEncoder  -->  LatentDecoder  -->  LocalDecoder  -->  Output (B, N, 5)
                   [DTEM merging]     [ToMe merging]      [no merging]       [unmerge via S]
```

Training uses three forward passes with a combined loss:
1. **Regular MTR** -- full pipeline reconstruction (trains all params)
2. **Latent MTR** -- ToMe-compressed latent space reconstruction (trains encoder/decoder, not local encoder)
3. **AMTM** -- adaptive masking biased toward under-merged positions (trains all params)

### Summary of model operations

The total loss for MergeDNA is the sum of three individual losses: `MTR`, `Latent MTR`, and `AMTM`. The total loss computation thus requires three forward passes. The following diagram shows the `MTR` pass on the first row, the `Latent MTR` pass on the second row, and the first step of the third pass (`AMTM`) at the bottom in a backwards branch. Not shown is the application of the $M_N$ output of this third pass to the input $X_N$ and the passing of the resulting masked input through the top branch. (The third branch is shown backwards to avoid giving the impression that it directly gives rise to the output and loss computation as the first branches do.)

$$
\begin{align*}
X_N \xrightarrow{\mathcal{E}_\phi+\text{\tiny HybridDTEM}} & Z_L, \mathcal{S} \xrightarrow{\mathcal{E}_\psi} Z'_L \xrightarrow{\mathcal{E}_\omega} \hat{Z}_L \overset{\text{detokenizer}}{\boxed{\xrightarrow{\mathcal{U}(\hat{Z},\mathcal{S})} \bar{Z}_N \xrightarrow{\mathcal{E}_\zeta}}} \hat{X}_N\\
& \begin{array}{cl}
  \Bigg\downarrow & \hspace*{-3mm} {\footnotesize\mathcal{E}_\psi(\mathtt{Z\_L.detach()}, \mathcal{S})} + \text{\footnotesize ToMe}
\end{array}\\[-2mm]
& Z'_K, \mathcal{S}' \  \xrightarrow{\mathcal{U}(Z'_K, \mathcal{S}')} \bar{Z}_L \xrightarrow{\mathcal{E}_\omega} \hat{Z}_L \overset{\text{detokenizer}}{\boxed{\xrightarrow{\mathcal{E}_\zeta}}} \hat{X}_N\\[1mm]
& \begin{array}{cl}
  \Big\downarrow & \hspace*{-3mm} \mathcal{S}'
\end{array}\\
M_N \xleftarrow{\mathcal{U}(M_L,\mathcal{S})} M_L \xleftarrow{\text{sample}} \  & P_L 
\end{align*}
$$

where $\mathcal{U}(\hat{Z},\mathcal{S}) = \mathcal{S}^\top \hat{Z}$.

### Files

| File | Description |
|------|-------------|
| `model.py` | `MergeDNA` model class with three-pass training logic |
| `modules.py` | `LocalEncoder`, `LatentEncoder`, `LatentDecoder`, `LocalDecoder` |
| `layers.py` | Transformer blocks, multi-head attention, RoPE |
| `merging.py` | `DTEMMerger` (local, learnable) and `ToMeMerger` (global, bipartite matching) |
| `loss.py` | `merge_dna_loss` combining the three sub-losses |
| `utils.py` | `DNASequenceProcessor`, merge rate sampling |
| `train.py` | Training/evaluation script |
| `test_e2e.py` | End-to-end test suite (11 tests) |

## Quick start

```bash
# Setup
conda create --name genomic --clone pytorch
conda activate genomic
pip install genomic-benchmarks

# Run tests
python -m code.test_e2e

# Train (CPU smoke test, ~5 min)
python -m code.train --epochs 2 --batch_size 8 --dim 64 --seed 42
```

## Training results

Smoke test on `dummy_mouse_enhancers_ensembl` (1,210 mouse genomic sequences, truncated to 256bp). Model: dim=64, 4 heads, 471K params, RoPE enabled. Evaluation masks 15% of non-N positions and measures reconstruction accuracy at those positions.

```
seed=42, batch_size=8, lr=1e-4, AdamW

[Epoch 0] Eval loss: 2.7702, Accuracy: 0.0000
[Epoch 1] Train loss: 1.5017, Eval loss: 1.5204, Accuracy: 0.2376
[Epoch 2] Train loss: 1.0710, Eval loss: 1.6685, Accuracy: 0.2469
```

- Chance-level accuracy is 0% (model outputs N at masked positions before training)
- After 2 epochs the model reconstructs ~25% of masked nucleotides from context
- Train loss decreasing while eval loss plateaus indicates overfitting on this small dataset

