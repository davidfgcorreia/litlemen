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

## Noise floor, 30M baseline (2026-12-21)

Same config (lr 2e-3) with 5 seeds. The seed sets both the initial weights and
the order of the training data. Seed 0 is the 2e-3 run from the sweep above.

| Seed | Final bits per byte |
|---|---|
| 0 | 1.1772 |
| 1 | 1.1781 |
| 2 | 1.1768 |
| 3 | 1.1724 |
| 4 | 1.1734 |

Mean 1.1756, standard deviation 0.0025, range 0.0057.

What this means for later experiments:

- The 0.0014 gap between lr 2e-3 and 4e-3 in the sweep is smaller than the
  noise, so those two are a tie.
- One run against one run: the difference between two runs has a standard
  deviation of about 0.0025 × √2 ≈ 0.0036, so a single-seed change needs to
  improve by more than about 0.007 (two standard deviations) to count.
- Smaller effects need several seeds per side: with 3 seeds each, the bar
  drops to about 0.004.

Command: `uv run python -m train.pretrain configs/baseline.toml --seed <n> --out runs/seeds/seed<n>`
