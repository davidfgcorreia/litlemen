# litlemen

A small English language model, pretrained from scratch on one 8 GB laptop GPU.
The aim is to learn the methods researchers use for small models, not just to
get a model that runs.

- `PLAN.md`: the stages, from baseline to release.
- `docs/research.md`: what the plan is based on, with sources and GPU measurements.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU.

```sh
uv run python -m data.prepare configs/data.toml       # download FineWeb-Edu, train the tokenizer
uv run python -m train.overfit configs/overfit.toml   # sanity check: overfit one batch
uv run python -m train.pretrain configs/baseline.toml # train; rerun the same command to resume
uv run python -m train.sample runs/baseline "The water cycle is"
uv run pytest
```
