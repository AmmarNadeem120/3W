# Attribution

## Project Sources

### NoBOOM

The proposed primary dataset and benchmark are provided by the NoBOOM project:

- Repository: https://github.com/wagner-d/noboom
- Dataset: https://www.kaggle.com/datasets/faebs94/noboom-anomaly-detection-in-chemical-processes
- Paper: https://openreview.net/forum?id=qiLboR0ocm
- Dataset version: 1.0.0
- Dataset DOI: https://doi.org/10.26204/data/13
- Dataset license: CC BY-SA 4.0
- Helper-code revision audited: `f810947b70f37cdf8fea95aa7200c9f7769b2595`
- Helper-code license: MIT

The project initially uses the `batch_dist_ternary_1_butanol_2_propanol_water` subset. Raw data is downloaded directly from the public release and is not committed to this repository. The preprocessing and split manifests developed here will be original project work.

### ODIN Design Influence

ProcessSentinel is informed by evaluation patterns previously explored in the user's ODIN work, including complete-run splitting, chronological replay, locked audits, cost-aware alert thresholds, and persistent experiment evidence.

No ODIN production data, proprietary process information, model weights, screenshots, or source files are included in this repository. Any future code reuse must be approved, copied in a clearly separable form, and attributed to the exact source path and revision.

### Course Material

The PCA, latent-factor, autoencoder, neural-network training, and Transformer designs will be based on the supplied ECE 685 and ECE 387 course material. Exact lecture references will be added beside the corresponding implementation and in the technical walkthrough.

## AI Development Tools

OpenAI Codex generated or substantially drafted the following work:

- Initial repository structure, package metadata, README, setup guide, project
  plan, rubric ledger, and smoke test on November 22, 2026.
- Checksum-validating NoBOOM subset extraction, dataset audit, and associated
  tests on November 22, 2026.
- Strict run loading, deterministic split-manifest construction, z-score and
  PCA baselines, phased event metrics, development-only experiment runner,
  plots, and tests on November 23, 2026.

Codex also diagnosed and revised several incorrect or incomplete initial
assumptions:

- The first audit incorrectly treated soft-fault labels in five nominal files
  as contamination. The audit was changed to make the target label explicit
  while preserving secondary labels for later analysis.
- The first split policy grouped all nominal data by operating point, making
  ordinary validation unintentionally out-of-distribution. The normal split
  was changed to preserve complete runs; operating-point holdout remains a
  separate planned OOD experiment.
- The first thresholded baselines exceeded the declared validation false-alarm
  ceiling. The report preserves that negative result rather than calling the
  development leader a qualified model.
- Test temporary paths and package import configuration were corrected so the
  suite runs reproducibly in the project workspace.

Automated tests verify stated code invariants, but they do not establish the
student's understanding. Student review status is currently pending a guided
code walkthrough, independent explanation of the main calculations, and final
sign-off before submission. This file will record the student's subsequent
modifications and debugging after that review.

AI-assisted source files carry file-level comments at the granularity required
by the course policy. Generated code will not be claimed as understood until
the walkthrough and review are complete.

## Third-Party Libraries and Models

Every library appears in `requirements.txt`. Pretrained models, copied algorithms, adapted snippets, and external figures will be added here with their source, license, and nature of use before they enter the project.
