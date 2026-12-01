# 3W Benchmark 2 Metrics and Alarm Thresholds

## Dataset and public benchmark

The 2019 paper introduces one 3W dataset and two benchmark tasks. The full
original release contains 1,984 multivariate time series across 21 physical
wells, including real, simulated, and hand-drawn examples. The sensor traces
contain eight process variables sampled at one-second intervals.
Benchmark 2 uses only real fault instances in event types 1, 2, 5, 6, 7,
and 8 that contain at least 20 minutes of normal readings. The pinned Notebook
2 release supplies 52 candidates and retains 36 from 15 wells. It uses no
external dataset. [Vargas et al., §3 and §4.2](https://themys.sid.uncu.edu.ar/rpalma/HC_No_Convencionales/Datasets/Realistic_Dataset1-s2.0-S0920410519306357-main.pdf)

The notebook fits a separate detector for each instance using nine normal
three-minute windows. Each round tests six different normal windows and six
fault windows from the same instance. The sampler can overlap adjacent
windows. The audit found overlapping observations in the last normal training
and first normal test windows in 13 instances, with a maximum overlap of 107 of
180 observations. The direct comparison uses the same instances, window
boundaries, and labels, including this overlap. The authors' fixed
configurations did not use a separate validation partition. Our direct
comparison likewise used fixed settings and fitted each model on that
instance's nominal training windows. [Authors' benchmark notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb)

## Authors' other statistics

The paper specifies average and sample standard deviation across instances
for precision, recall, and F1. The notebook micro-averages across both labels,
so all three equal accuracy for a given instance. With 12 test windows in every
instance, averaging those scores gives the same answer as dividing all correct
decisions by 432. Isolation Forest was correct on 314 windows and the fixed
stacked LSTM on 329. Their sample standard deviations were 0.182151 and 0.145232.
[Direct comparison](3w_benchmark2_comparison.md)

The notebook also reports wall-clock times, plots the per-instance score
distributions, and uses Friedman and Holm tests. Its overall Friedman p-value
was about `1.45e-9`. Its Holm-adjusted Isolation Forest versus dummy p-value
was about `0.000161`. Our direct LSTM comparison instead estimates the paired
LSTM-minus-Isolation-Forest difference. Its 95% well-bootstrap interval was
−5.0 to +11.7 percentage points. [Authors' benchmark notebook, cells 24–33](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb)

| Model and timing source | Mean training per instance | Mean scoring for 12 test windows |
| --- | ---: | ---: |
| Published notebook Isolation Forest | 85.6 ms | 27.3 ms |
| Local replay Isolation Forest | 85.3 ms | 17.3 ms |
| Local stacked LSTM | 197.1 ms | 1.70 ms |
| Local causal Transformer | 479.2 ms | 7.80 ms |
| Local denoising autoencoder | 491.6 ms | 0.52 ms |

Local model timings came from sequential reruns on the same machine. The
neural training timer includes scoring the nominal training windows for
their cutoff. Local and published model timings exclude feature
preprocessing. Model library versions differ. These timings measure the
model stage, with separate preprocessing costs for deployment.

## Validation-only threshold study

Lecture 03, pp. 9 and 24–27, connects the alarm cutoff to the tradeoff between
fault recall and false positives. Lecture 02, pp. 27 and 35, separates
parameter selection from testing. Lecture 04, p. 10, motivates combining
model scores. We compared the two temporal models and ensembles with LSTM
weights 0.25, 0.50, and 0.75. We divide each neural score by its original
nominal training cutoff, apply a logarithm to one plus that ratio, and average
the transformed component scores with the declared weights.

The threshold sweep chooses the highest validation micro-F1 under either
a 5% validation false-positive-rate ceiling or the published control's
observed rate on the same validation wells. Ties favor fewer validation
false positives, followed by higher fault F1. We froze the winning candidate
and threshold for each budget before computing its test metrics on five
wells with 54 normal and 54 fault windows. The published Isolation Forest
was also recalibrated with the same rule using margins from its verified
legacy replay.

| Validation policy | Test model | Test micro-F1 | Test fault F1 | Test fault recall | Test false alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Original notebook cutoff | Published Isolation Forest | 0.7037 | 0.6596 | 57.4% | 9 / 54 (16.7%) |
| 5% ceiling | 25% LSTM + 75% Transformer | 0.7037 | 0.6667 | 59.3% | 10 / 54 (18.5%) |
| 5% ceiling | Recalibrated Isolation Forest | 0.5463 | 0.1695 | 9.3% | 0 / 54 (0.0%) |
| Published control's validation rate | Stacked LSTM | 0.6852 | 0.6964 | 72.2% | 19 / 54 (35.2%) |
| Published control's validation rate | Recalibrated Isolation Forest | 0.6667 | 0.5610 | 42.6% | 5 / 54 (9.3%) |

The 5% ceiling allowed two false alarms among 42 normal validation windows.
The winning ensemble used both and caught 28 of the 42 validation fault
windows. On test it tied the published operating point in micro-F1, caught
one additional fault, and raised one additional false alarm. The validation
ceiling did not carry over to the test wells. The second ceiling was 17 of
42 validation normal windows. These are shared validation ceilings, and the
measured test false-positive rates differ.

| Score on the same test wells | ROC AUC | Average precision |
| --- | ---: | ---: |
| Replayed Isolation Forest | 0.711 | 0.755 |
| Stacked LSTM | 0.770 | 0.788 |
| Causal Transformer | 0.777 | 0.800 |

The ROC AUC and average precision summarize score ranking across cutoffs.
We computed these from the original continuous scores as a supplementary
analysis. The authors reported the fixed-cutoff measures above. These
figures describe the balanced 3W sample.

This is a follow-up study using the same original per-instance fitted models.
Only the operating policy was selected on separate validation wells. Each
test-instance detector still used that instance's nine nominal windows,
as the notebook specifies. The full 36-instance fixed run remains the
head-to-head paper comparison. A fully end-to-end held-out-well study still
needs models trained on development wells.

[Machine-readable results](3w_operating_points.json) ·
[Study runner](../../benchmark/scripts/study_3w_operating_points.py)

## Same-ensemble cutoff check

The four-model ensemble saved a continuous score and its original
per-recording cutoff for every test window. Dividing the score by that
cutoff gives a dimensionless ratio. The default alarm fires above 1.
I kept all four fitted models and weights fixed, then swept a single
threshold on those ratios on the three validation wells. The same 5%
validation ceiling allowed at most two false alarms among 42 normal
windows. The chosen cutoff was 225.138 on the ratio scale, with 21 fault
windows caught and two false alarms on validation.

The sweep evaluated 85 cutoffs on 84 validation windows. It chose the most
correct decisions within the false-alarm budget. These four candidates
show the tradeoff near the selected cutoff.

| Relative cutoff (rounded) | Correct / 84 | Fault windows caught / 42 | False alarms / 42 |
| ---: | ---: | ---: | ---: |
| 74.854 | 61 | 22 | 3 |
| 99.159 | 60 | 21 | 3 |
| **225.138** | **61** | **21** | **2** |
| 561.403 | 60 | 20 | 2 |

| Detector or cutoff on the same 108 test windows | Micro-F1 | Fault windows caught / 54 | False alarms / 54 |
| --- | ---: | ---: | ---: |
| Original nominal cutoff | 57.41% | 53 | 45 (83.33%) |
| Validation-selected cutoff | 82.41% | 37 | 2 (3.70%) |
| Earlier screened cross-sensor ridge | 82.41% | 47 | 12 (22.22%) |

The threshold avoided 43 false alarms and gave up 16 fault detections.
Compared with the earlier screened ridge on the same subset, the calibrated ensemble
avoided 10 false alarms and caught 10 fewer faults. Both made 89 correct
decisions. That earlier ridge scored 87.27% across all 432 windows.
This is a retrospective check on five designated test wells within the
original real dataset. Each model still fits on nine normal windows from
the recording it scores. The full-benchmark default FPR is 73.61% (159/216).
The matched cutoff comparison is 83.33% → 3.70% (45/54 → 2/54) on the five test
wells. Reserving those wells for evaluation keeps the records used to
choose the cutoff out of this cutoff comparison. The main paper
comparison still uses all 432 original windows.
[Saved sweep result](3w_operating_points.json) · [Window scores](3w_ensemble_cutoff_scores.csv) · [Threshold code](../../benchmark/src/process_sentinel/three_w/operating_points.py)

To reproduce the cutoff sweep and its window scores, run the legacy replay
and CPU neural comparison first:

```powershell
python benchmark/scripts/study_3w_operating_points.py --output runs/3w-operating-points/results.json --ensemble-trace-output runs/3w-operating-points/scores.csv
```
