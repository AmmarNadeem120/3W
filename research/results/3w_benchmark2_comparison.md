# 3W Benchmark 2 Model Comparison

The stacked LSTM scored **0.761574 mean micro-F1**, 3.47 percentage points
above the authors' **0.726852** Isolation Forest. It detected 31 additional
fault windows and raised 16 additional false alarms. The paired uncertainty
interval includes zero.

| Detector | Mean micro-F1 | Sample SD | Fault precision | Fault recall | Fault F1 | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stacked LSTM | 0.761574 | 0.145232 | 0.750400 | 0.856481 | 0.771931 | 0.333333 |
| Causal Transformer | 0.729167 | 0.212109 | 0.680159 | 0.671296 | 0.650182 | 0.212963 |
| Published Isolation Forest | 0.726852 | 0.182151 | 0.705243 | 0.712963 | 0.684585 | 0.259259 |
| PCA reconstruction | 0.664352 | 0.145687 | 0.627715 | 0.976852 | 0.754191 | 0.648148 |
| Four-model ensemble | 0.625000 | 0.145706 | 0.599778 | 0.986111 | 0.734643 | 0.736111 |
| Denoising autoencoder | 0.590278 | 0.128135 | 0.569228 | 0.986111 | 0.713772 | 0.805556 |

Each metric in this table is computed per recording and averaged over the
same 36 recordings. The original test has six normal and six abnormal
windows per recording, so its micro-F1 equals accuracy. The
[full-cohort audit](3w_comprehensive_audit.md#full-cohort-results-and-metric-definitions)
also reports pooled fault precision and fault F1 from the window counts.
The LSTM led the Isolation Forest in 18 instances, tied in seven, and trailed
in 11. A descriptive paired bootstrap sampled the 15 physical wells with
replacement 10,000 times, carried all instances of each sampled well into the
resample, and recomputed the mean difference. The 95% percentile interval was
**−5.0 to +11.7 percentage points**. The reported score shows an improvement on
this benchmark run. The interval leaves the size and direction of the gain on
new wells uncertain.

## Ensemble impact

The four-model ensemble detected
98.61% of fault windows and raised alarms on 73.61% of normal windows. The
strongest individual member, LSTM, raised alarms on 33.33% of normal windows.
Equal weights gave the reconstruction scores substantial influence, and
the nominal-window cutoff did not transfer well to normal test windows.
The causal Transformer had the lowest false-positive rate in this comparison
and motivated a validation-calibrated temporal ensemble. A follow-up
changed only the four-model blend's cutoff and cut its false alarms
from 45 to 2 on the same 108 test windows, with 16 fewer fault
detections. [Matched cutoff comparison](3w_operating_points.md#same-ensemble-cutoff-check)

## Experimental controls

- Run every detector on the original per-instance training and test windows,
  including the published labels and eligibility rule.
- Use the original replay trace for the Isolation Forest decisions. Verify all
  432 control decisions against the saved authors' notebook replay.
- Fit every new model, score scale, and threshold on nominal training windows.
  Preserve the original sampling while filtering numerically constant
  channels for the new models.
- Use one fixed neural training seed and the
  [comparison config](../../benchmark/configs/3w_benchmark2_comparison.json). Report the
  fitted candidates and the four-model ensemble.

The [machine-readable summary](3w_benchmark2_comparison.json) records the
packages, data fingerprint, and control trace hash. The
[case-level metrics](3w_benchmark2_comparison_rows.csv) can be used to check
the paired comparison. The [runner](../../benchmark/scripts/models/compare_architectures.py)
also exports all 2,592 model-window decisions and per-epoch training losses.
The [claim audit](../3W_CLAIM_AUDIT.md#course-concepts)
maps the model choices to the course lectures.

## Training curves

The two forecasters log mean squared error after each of 20 training epochs.
The plot shows the median and middle half of the 36 per-recording histories.
We wanted to see how quickly each model learned ordinary sensor dynamics
and how much that varied across recordings.

![Median training losses and interquartile bands for both neural forecasters](figures/3w_training_curves.png)

Median normal-training MSE fell from 0.042635 to 0.000857 for the LSTM and
from 0.399103 to 0.008066 for the Transformer. These curves measure
optimization on nominal training readings. Alarm quality comes from the
separate benchmark decisions above. [Plot script](../../benchmark/scripts/reporting/plot_training_curves.py)
