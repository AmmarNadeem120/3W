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

OpenAI Codex assisted with the initial repository structure and first drafts of `README.md`, `SETUP.md`, `ATTRIBUTION.md`, `docs/PROJECT_PLAN.md`, `docs/RUBRIC_EVIDENCE.md`, package metadata, and the smoke test on November 22, 2026.

For subsequent work, this section will record:

- What code or prose an AI tool generated.
- What was changed after generation.
- Bugs, incorrect assumptions, or design problems found and corrected by the student.
- Decisions and experiments performed independently by the student.

AI-assisted source files will carry file-, class-, or function-level comments at the granularity required by the course policy. Generated code will not be accepted without review, testing, and demonstrated understanding.

## Third-Party Libraries and Models

Every library appears in `requirements.txt`. Pretrained models, copied algorithms, adapted snippets, and external figures will be added here with their source, license, and nature of use before they enter the project.
