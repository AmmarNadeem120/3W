# Causal Temporal Transformer

## Method

The model receives the previous 30 one-second sensor vectors and predicts the next 17-sensor vector. The target second and every future reading are excluded from the input. Anomaly score is mean squared one-step prediction error.

Each past sensor vector is projected into a learned embedding, combined with a learned positional embedding, and processed by Transformer self-attention. The prediction is the latest observed state plus a learned temporal residual, which preserves a persistence baseline while adapting to recent dynamics.

All configurations use run-balanced shuffled causal windows, AdamW weight decay, dropout, layer normalization, learning-rate reduction, gradient clipping, and early stopping. CUDA automatic mixed precision is enabled when a CUDA build is available.

## Validation-Selected Architecture Search

Selection uses nominal validation prediction loss and validation false-positive rate only. Development fault labels do not choose the architecture.

| Candidate | d_model | Heads | Layers | FFN | Parameters | Best epoch | Validation loss | Validation FPR | AUPRC | Event recall | EDF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer_small` | 24 | 4 | 1 | 48 | 6,545 | 15 | 0.875522 | 0.1799 | 0.2024 | 0.7742 | 0.2500 |
| `transformer_balanced` | 32 | 4 | 2 | 64 | 19,313 | 15 | 0.782593 | 0.1716 | 0.2169 | 0.7742 | 0.2500 |
| `transformer_wide` | 48 | 4 | 2 | 96 | 41,249 | 15 | 0.744140 | 0.1749 | 0.2218 | 0.8065 | 0.2800 |

## Selection and Result

**Validation-selected configuration:** `transformer_wide`
**Development leader:** `transformer_wide`
**Qualification status:** not qualified

The selected model has 41,249 parameters. Its best checkpoint was epoch 15 of 15 completed epochs. Validation false-positive rate is 0.1749. Development AUPRC is 0.2218, event recall is 0.8065, and early-detection frequency is 0.2800.

Training took 238.1 seconds on cpu. Mixed precision used: False. Development inference averaged 76.23 microseconds per observation.

All three candidates reached their best validation checkpoint at the final CPU epoch. A longer CUDA mixed-precision refinement of the selected architecture is therefore justified before final model comparison.

## Example Explanation

- Run: `operating_point_013/test_anormal_experiment_001.csv`
- Largest one-step prediction residuals during the labeled fault: LS701, FT703, FT704

## Figures

- `reports/figures/transformer_training_curves.png`
- `reports/figures/transformer_score_distributions.png`
- `reports/figures/transformer_example_run.png`

The first 30 seconds of each run are warm-up and cannot alert. The final test partition was not loaded or scored.
