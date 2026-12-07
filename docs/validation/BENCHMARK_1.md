# Benchmark 1 held-out recording comparison

Vargas’s released demo uses event type 1, an abrupt increase in basic sediment
and water. It holds out each of five real recordings in turn and tests 45 windows
from that recording. Each window contains 60 readings sampled one minute apart.
The notebook labels it using the next downsampled observation. All models here
score exactly those same 225 windows under each of the seven training-source
mixes. Three of the five recordings also appeared in the project’s Benchmark 2
development. Some folds include training recordings from the same well as the
held-out recording.
[Pinned Vargas notebook](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_1_benchmark_impact_of_using_simulated_and_hand-drawn_instances.ipynb)

## Fitting and scoring

- **Vargas’s classifiers** use the original notebook, including its sampling,
  feature extraction, classifiers, and labels. The replay checks the seven
  scenario means and four classifier means from the notebook’s saved tables.
- **Project detectors** reuse the sensor selection and standardization from
  each Vargas training fold. Detection models fit on the five-reading healthy
  windows only. Each 60-reading test window supplies twelve five-reading blocks.
  The detector averages their scores and makes one decision for the full window.
  The neural models keep their training epochs and scale batch sizes using only
  the fitting-window count to keep updates per epoch close to Benchmark 2.
  Ridge uses forecast lags of one, two, and three readings and computes shifts
  between consecutive readings. The ensemble uses the multiplier previously
  selected on simulations for Benchmark 2. Project fitting uses CUDA.
- **Fernandes-style LOF** is an adaptation to Benchmark 1. It learns from the
  same healthy fitting blocks as the project detectors, using Fernandes’s
  six sensor summaries, Euclidean distance, novelty detection, up to 20 neighbors,
  and the default LOF offset. The decision uses the mean signed LOF score across
  a test window’s blocks.

## Replay agreement

The replay matches nine of the eleven displayed means to the notebook’s
precision. Random Forest matches at 82.4762% when averaged across all seven
mixes. Gradient Boosting has two fewer correct decisions in aggregate, both
from the real-plus-hand-drawn mix. The classifier mean is 78.54% in the replay
and 78.67% in the saved notebook. Rerunning that mix with the notebook’s original
table-building loop gives the same local decisions across all five folds.

## Interpreting the scores

The test set has 191 fault windows and 34 normal windows. With 45 decisions per
recording, mean micro-F1 equals the overall share of correct decisions. Alarming
on every window gives 84.89% mean micro-F1 and a 100% false-positive rate.
The explorer reports fault recall, false-positive rate, and precision alongside
mean micro-F1.
The adapted models used fixed rules for this comparison.

Cross-sensor ridge raised an alarm on all 225 windows under each training mix,
matching the always-alarm rule. Vargas’s Random Forest led the real-plus-simulated
mix with 96.89% mean micro-F1, 190 fault windows caught, and six false alarms.
With real-only training, the project Transformer scored 80.00% with 159 fault
windows caught and 13 false alarms. On that mix, Random Forest caught 109 faults
and raised three false alarms, and the adapted LOF caught 122 and raised 13.

[Window decisions and metrics](../results/3w_benchmark1.json) ·
[Vargas replay](../../src/replays/replay_benchmark1.py) ·
[Adapted model runner](../../src/scripts/models/benchmark1.py) ·
[Explorer](../explorer/index.html)
