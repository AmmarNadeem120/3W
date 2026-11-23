# Data Directory

Raw and processed datasets are deliberately excluded from Git.

Planned layout:

```text
data/
  raw/          Authoritative downloaded files
  interim/      Reversible normalized source conversions
  processed/    Deterministic model-ready arrays and split manifests
```

Do not place ODIN exports, company process data, controlled recipes, proprietary identifiers, or screenshots in this directory.

## NoBOOM v1.0.0

- Source: https://www.kaggle.com/datasets/faebs94/noboom-anomaly-detection-in-chemical-processes
- DOI: https://doi.org/10.26204/data/13
- License: CC BY-SA 4.0
- Download size: 311,260,795 bytes
- SHA-256: `812153A4EF49CF84CC27581D904CC85AD7FCAD1ECB222E16CE91B605E143B40F`
- Complete uncompressed release: approximately 7.65 GB
- Selected initial subset: `batch_dist_ternary_1_butanol_2_propanol_water`
- Selected subset size: approximately 79 MB across 91 experiment CSVs

Use `scripts/extract_noboom_subset.py` rather than manually expanding the full archive. See `SETUP.md` for tested commands and `reports/data_audit_bpw.md` for the measured schema and label audit.
