# Train/test overlap audit

**In short:** every detector learns from nine healthy windows of a recording and is then
tested on 12 other windows from the same recording. In the setup released with the
Vargas and Fernandes papers, some of those healthy "study" windows overlap a test window,
so the detector has already seen part of what it is tested on. I kept that
setup for the main comparison, measured how much it matters, and reran every detector
without it. The ranking does not change.

## What I found

- Both papers' released notebooks pick exactly the same fitting and test windows, and so
  does this project's code.
- 16 of the 216 normal test windows, in 13 of the 36 recordings, share readings with a
  fitting window. No fault window is affected.
- The worst case shares 107 of 180 readings: the first normal test window of
  `2/WELL-00011_20140515110134.csv` repeats the readings from 11:12:35 to 11:14:21 on
  May 15, 2014 that the ninth fitting window already contained.
- Seeing part of a normal window during fitting makes a false alarm on it less likely, so
  the overlap can flatter every detector's false-alarm rate.

## What changes without the overlap

In the 13 affected recordings, the nine fitting windows are moved earlier so they end before
the first test reading. Everything else stays the same: the 432 test windows, each paper's
algorithm and alarm rule, and the project detectors’ settings.

| Detector | Mean micro-F1, published → overlap removed | Faults caught (of 216) | False alarms (of 216) |
| --- | ---: | ---: | ---: |
| Vargas Isolation Forest | 72.69% → 70.37% | 154 → 151 | 56 → 63 |
| Fernandes LOF | 87.04% → 85.65% | 198 → 199 | 38 → 45 |
| Cross-sensor ridge | 87.50% → 87.04% | 180 → 186 | 18 → 26 |
| Four-model log average, default cutoff | 62.96% → 62.50% | 212 → 212 | 156 → 158 |
| Four-model log average, tuned cutoff | 81.02% → 80.09% | 139 → 139 | 5 → 9 |

False alarms rise for every detector once the overlap is gone, which is what the overlap
would predict. Among the three main detectors, ridge still makes the most correct decisions
and raises the fewest false alarms, and Fernandes still catches the most faults.
The [ensemble cutoff study](results/ensemble_overlap/raw_split_check.json) uses
overlap-free fits for cutoff selection and reports both protocols on the real windows.

## Evidence and reproduction

[`reproduce.bat`](../../reproduce.bat) runs this audit along with everything else.

- Paper refits: [`audit_sampler_overlap.py`](../../src/validation/audit_sampler_overlap.py)
  runs each pinned notebook twice, with the published and the overlap-free windows.
- Ridge refit and combined comparison: [`flagship_overlap.py`](../../src/validation/flagship_overlap.py).
  With the published windows, the three refits reproduce all 1,296 original decisions.
- Results: [summary](results/sampler_overlap/summary.json) ·
  [every window decision](results/sampler_overlap/predictions.csv) ·
  [ensemble and standalone models](results/ensemble_overlap/test_predictions.csv)
- Pinned notebooks:
  [Vargas](https://github.com/ricardovvargas/3w_dataset/blob/507442cd550cd5dfcb42948c693b20bd4bac116b/demo_2_benchmark_anomaly_detection.ipynb) ·
  [Fernandes](https://github.com/wanderfernandesjunior/mestrado/blob/265efc54dd79a53677def8b32bd3959b494cc78c/%5BMestrado%5D%202.0%20Experimentos%20usando%20inst%C3%A2ncias%20reais%20%28sklearn%29%20com%20tsfresh.ipynb)
