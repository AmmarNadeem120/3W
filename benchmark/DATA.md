# Data

The [setup guide](../SETUP.md#2-download-and-extract-the-frozen-3w-source)
explains how to verify the pinned archive and extract the benchmark data.
The extraction script creates this local directory automatically:

```text
data/raw/3w-benchmark2/data/
```

It contains event-code directories `1`, `2`, `5`, `6`, `7`, and `8`, with 52
real instance CSV files in total. Of those, 36 satisfy the benchmark's
eligibility rules. [Data audit](../research/results/3w_data_audit.md)
