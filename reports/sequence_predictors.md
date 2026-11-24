# Published-Style Sequence Predictor Challengers

## Method

The `lstm_published` candidate adapts TimeSeAD's Malhotra LSTM-P configuration: the previous 50 sensor vectors feed stacked LSTMs with hidden widths 30 and 20, which jointly predict the next three sensor vectors. The detector aligns all forecasts available at a timestamp and scores the joint residual using a shrinkage Mahalanobis distance learned from nominal calibration runs.

The TCN candidates replace recurrence with left-padded dilated temporal convolutions adapted from TimeSeAD's TCN-S2S-P. Every input is strictly historical. All models train only on nominal runs with run-balanced sampling, AdamW, early stopping, scheduling, and gradient clipping.

## Controlled Results

| Candidate | Family | Context | Horizon | Parameters | Best epoch | Validation loss | Validation FPR | AUPRC | Point F1 | Event recall | EDF | ALARM/event |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_published` | lstm | 50 | 3 | 11,111 | 12 | 1.046346 | 0.4163 | 0.3137 | 0.3402 | 0.8710 | 0.3704 | -16.0445 |
| `lstm_long` | lstm | 100 | 5 | 26,275 | 20 | 1.300584 | 0.3946 | 0.2152 | 0.2603 | 0.8387 | 0.2692 | -53.4969 |
| `tcn_published` | tcn | 50 | 3 | 19,027 | 3 | 1.031624 | 0.4203 | 0.3196 | 0.3385 | 0.8710 | 0.3704 | -15.4209 |
| `tcn_residual` | tcn | 100 | 5 | 75,701 | 8 | 1.047651 | 0.4306 | 0.1953 | 0.2668 | 0.8387 | 0.3077 | -25.7762 |

## Selection

- Validation-selected configuration: `tcn_published`
- Development leader: `tcn_published`
- Qualification status: not qualified
- Selected inference time: 48.54 microseconds per observation

The NoBOOM paper reports LSTM-P on the full `batch bpw` task, whereas this project targets phased hard faults under a different complete-run split. Its published values are therefore methodological context, not a directly comparable leaderboard score. The locked test partition was not loaded or scored.
