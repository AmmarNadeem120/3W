# Attribution

## Individual contributions

Ammar Nadeem completed this project individually. He chose to reproduce 3W
Benchmark 2, set the comparison criteria, and directed the investigation of
window overlap, false alarms, and detector design. He chose which experiments
to include and is responsible for interpreting the results and presenting the
work. The sections below credit published sources, software, and AI assistance.

## Dataset and published methods

- **Vargas et al.** The paper and public 3W release supply the data, original Benchmark 2 protocol, and Isolation Forest reference. The replay executes the authors’ `demo_2_benchmark_anomaly_detection.ipynb` at revision `507442cd550cd5dfcb42948c693b20bd4bac116b` from the MIT-licensed 3W repository. The project sampler independently implements the same window selection for comparison. [Paper](https://doi.org/10.1016/j.petrol.2019.106223) · [Data release](https://doi.org/10.17632/r7774rwc7v.1) · [Pinned 3W source](https://github.com/ricardovvargas/3w_dataset/tree/507442cd550cd5dfcb42948c693b20bd4bac116b) · [Source manifest](data/3w_source.json)
- **Fernandes Jr., Komati, and Gazolli.** Their later study supplies the Local Outlier Factor comparison. The local replay captures window decisions from the authors’ notebook and verifies all 36 recording scores against its saved output. The window-level confusion counts in this project come from that rerun. [Paper](https://doi.org/10.1007/s13202-023-01710-6) · [Pinned notebooks](https://github.com/wanderfernandesjunior/mestrado/tree/265efc54dd79a53677def8b32bd3959b494cc78c) · [Replay source and checksums](models/3w_fernandes_reference.json)
- **Benchmark 1 follow-up.** Codex ran Vargas’s event-1 notebook from the same pinned 3W revision, captured the supervised classifier predictions, adapted the project detectors and Fernandes’s LOF to the held-out recording task, and added the protocol comparison to the explorer. [Benchmark 1 methodology](docs/validation/BENCHMARK_1.md)

## External software and course material

The project uses PyTorch for CUDA model fitting, NumPy and SciPy for numerical
work, pandas for sensor data and result tables, scikit-learn for standardization
and evaluation, threadpoolctl for CPU thread limits, and py7zr and multivolumefile
to extract the multipart 3W archive. The historical notebook environments also
use tsfresh and plotting libraries. Their pinned packages and versions are in the
dependency files. [Project requirements](requirements.txt) · [Vargas replay requirements](src/replays/3w_benchmark2_legacy_requirements.txt) · [Fernandes replay requirements](src/replays/3w_fernandes_replay_requirements.txt) · [Third-party notices](docs/THIRD_PARTY_NOTICES.md)

The Vargas replay uses the BSD-2-Clause STAC statistics library by Ismael
Rodríguez-Fdez, Adrián Canosa, Manuel Mucientes, and Alberto Bugarín. The runner
adapts the notebook’s Holm test call to the pinned STAC API. The replay bootstrap
uses the CPython Windows distribution for Python 3.6.8 and Anaconda’s Windows
distribution for Python 3.8.11. [Pinned STAC source](https://github.com/citiususc/stac/tree/afb5889c1952b52f27f78baf2061320ca075aa18) · [Bootstrap URLs and hashes](src/replays/setup_windows.py)

Course Lecture 02 informed ridge regression and validation. Lecture 03 informed
feature scaling, classification metrics, and threshold tradeoffs. Lecture 04
informed score averaging and controlled ablation. Lecture 05 informed dropout
in the neural comparisons.

## AI assistance

OpenAI Codex and Anthropic Claude helped implement, test, and document the
project under Ammar’s direction. Source files identify AI assistance where
applicable. The examples below describe the substantive work and how it was
checked or revised.

| Area | Assistance and verification |
| --- | --- |
| Data and published replays | Codex wrote the pinned archive extraction, paper-compatible sampling, and notebook replay harnesses. It investigated library-version differences and added checks against the saved Vargas decisions and Fernandes recording scores. |
| Model implementation | Codex implemented the shared preprocessing, PCA, denoising autoencoder, stacked LSTM, and causal Transformer. It compared several ways of combining their scores and implemented the four-model log average at Ammar’s direction. It fixed a numerical overflow from a near-constant sensor and addressed cases where PCA could select zero components. At Ammar’s direction, it added the causal ridge forecast, contemporaneous cross-sensor regression, and borderline alarm check, then compared controlled variants. |
| Training and evaluation | Codex moved project fitting to CUDA, verified neural weight updates, and added single-thread CPU inference timing. Codex and Claude audited which fitting and test windows shared readings. Claude independently checked this against the raw recordings. Codex implemented the simulation-only ensemble cutoff sweep and checked the frozen rule on real recordings. Claude cross-checked the selection from saved validation scores. |
| Reproduction | Claude assembled and tested the end-to-end reproduction script on a clean checkout, added output verification and a producer for the overlap summary, and reorganized the repository around the course deliverables. Codex added the pinned Windows replay bootstrap, updated the ZIP launcher, and verified explorer results against saved decisions. |
| Report and walkthrough | Codex drafted and revised the report, explorer, README, recording scripts, reflection text, and self-assessment evidence links from the saved experiments. The browser recording guide uses the same figures and examples as the explorer and report. Ammar set the presentation priorities and reviewed which findings to emphasize. |

Earlier AI-assisted exploration included a TCN prototype, optimizer trials,
and testing transfer across different wells. The submitted comparison focuses on
the reproducible 3W results and the evidence linked in the setup and report.
[Reproduction steps](SETUP.md#one-step-reproduction) · [Research report](docs/3W_REPORT.pdf)
