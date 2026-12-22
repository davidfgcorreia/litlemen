# Handoff

Where the project stands, for the next session. Last updated 2026-12-22.

## How we work

1. Claude does one step.
2. Claude gives a short, plain summary of what was done and what it means.
3. The user asks questions until they understand it.
4. The user says when to move to the next step. Nothing new starts before that.

Other rules:

- Commit and push to https://github.com/davidfgcorreia/litlemen after each
  finished, tested piece of work. No Claude co-author line in commits.
- Ask before starting any run that keeps the GPU busy for a long time.
- Keep `runs/`, `papers/` and `data/cache/` out of git.

## Status

Step A (trustworthy baseline) is done. Step B has not started. No training is
running.

| Result | Value |
|---|---|
| Baseline model | 30M parameters, 1024 context, 16k vocabulary |
| Training data | 803M tokens of FineWeb-Edu, one file |
| Speed | about 98,000 tokens per second on the RTX 5060 Laptop GPU |
| Test run | 300M tokens, about 51 minutes |
| Best learning rate (AdamW) | 2e-3; 4e-3 ties within noise |
| Baseline score, 5 seeds | 1.1756 ± 0.0025 bits per byte |

A change counts as real if one run beats the baseline by more than about
0.007, or by more than about 0.004 with 3 seeds on each side. Details are in
`docs/experiments.md`.

The 30M test model writes fluent but nonsensical text. That is expected; it
exists to compare methods cheaply. The final model (step D) is 97M to 125M
parameters trained on about 3.5B tokens.

## Next step

Step B, first experiment: AdamW against Muon on the 30M model. Muon needs its
own learning rate sweep. One run takes about 55 minutes; 3 seeds about 3 hours.
Write the prediction down before running.

Waiting for the user's go-ahead.

## Open questions for the user

- The commits show the user's Gmail address. They can switch to the GitHub
  no-reply address; rewriting history gets harder as it grows.
- The repo has no license. MIT is the common choice if others should reuse it.
- The name is spelled `litlemen` as the user typed it; `littlemen` may have
  been meant.

## Where things are

| Path | Contents |
|---|---|
| `PLAN.md` | Steps A to G with checkboxes |
| `docs/research.md` | Research behind the plan, sources, GPU measurements |
| `docs/experiments.md` | Every experiment's results |
| `runs/lr-sweep/`, `runs/seeds/` | Checkpoints and logs (not in git) |
| `papers/` | 29 downloaded papers (not in git) |

Commands are in `README.md`.
