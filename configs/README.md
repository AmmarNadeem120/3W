# Configuration

`3w_source.json` freezes the external repository commit, notebook hash, and all
four multipart archive hashes used by the benchmark replay.

`3w_main_model.json` freezes the flagship's full-window score and
borderline alarm screen. It retains the simulation and calibration
digests. The main runner consumes it directly.

`3w_short_window_reference.json` freezes the earlier detector with an extra
last-30 score for reproduction of the historical ablation.

`3w_fernandes_reference.json` pins the notebook, result files, and
recording-level metrics for the published LOF replay. The separate
`3w_fernandes_replay_requirements.txt` supplies its historical dependencies.

`3w_extension_split.json` defines the development, validation, and test
wells used to assess the ensemble cutoff and proposed for a future
shared-detector study. The
[split audit](../scripts/audit_3w_extension_split.py) verifies the
candidate-data fingerprint and checks that all eligible wells are assigned
exactly once. The flagship result uses the original per-recording
Benchmark 2 protocol.
