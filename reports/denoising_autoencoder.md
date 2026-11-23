# Denoising Autoencoder

## Method

The model is a custom symmetric multilayer perceptron trained only on nominal sensor observations. During training, Gaussian noise and random feature masking corrupt each batch. The network learns to reconstruct the original clean standardized reading. Anomaly score is mean squared reconstruction error across retained sensors.

Regularization uses dropout, AdamW weight decay, early stopping, layer normalization, learning-rate reduction, and gradient clipping. Run-balanced sampling prevents the longest historical runs from dominating each epoch.

## Validation-Selected Configuration Search

Architecture selection uses nominal validation reconstruction loss and validation false-positive rate only. Development fault labels are reported after selection and do not choose the architecture.

| Candidate | Hidden layers | Latent | Noise | Masking | Parameters | Best epoch | Validation loss | Validation FPR | AUPRC | Event recall | EDF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dae_compact` | (12, 8) | 3 | 0.05 | 0.05 | 788 | 4 | 1.253900 | 0.0606 | 0.3270 | 0.7097 | 0.2273 |
| `dae_balanced` | (14, 10) | 5 | 0.10 | 0.10 | 1,022 | 35 | 0.871424 | 0.0510 | 0.3253 | 0.7097 | 0.2273 |
| `dae_wide` | (16, 12) | 8 | 0.15 | 0.15 | 1,313 | 33 | 0.846796 | 0.0478 | 0.3211 | 0.6452 | 0.2500 |

## Selection and Result

**Validation-selected configuration:** `dae_wide`
**Development leader:** `dae_compact`
**Qualification status:** not qualified

The selected model has 1,313 trainable parameters. Its best checkpoint was epoch 33 of 35 completed epochs. Its validation false-positive rate is 0.0478. On development runs its AUPRC is 0.3211, event recall is 0.6452, and early-detection frequency is 0.2500.

Training took 81.4 seconds on CPU. Development inference averaged 0.73 microseconds per observation.

## Example Explanation

- Run: `operating_point_013/test_anormal_experiment_001.csv`
- Largest reconstruction residuals during the labeled fault: LS701, PDI702, T703

## Figures

- `reports/figures/autoencoder_training_curves.png`
- `reports/figures/autoencoder_score_distributions.png`
- `reports/figures/autoencoder_example_run.png`

The final test partition was not loaded or scored.
