# Experiments

Scores are held-out bits per byte (lower is better), measured on 192 batches
(6.3M tokens) at the end of each run. Mid-run evaluations use only 32 batches,
so they are not comparable with the final number.

## Learning rate sweep, 30M baseline (2026-12-21)

`configs/baseline.toml`, 300M tokens, seed 0, AdamW, cosine schedule, about
51 minutes per run.

| Learning rate | Final bits per byte |
|---|---|
| 1e-3 | 1.1855 |
| **2e-3** | **1.1772** |
| 4e-3 | 1.1786 |

2e-3 and 4e-3 differ by 0.0014, which may be within seed noise (not yet
measured). The baseline keeps 2e-3.

Command: `uv run python -m train.pretrain configs/baseline.toml --lr <lr> --out runs/lr-sweep/lr<lr>`
