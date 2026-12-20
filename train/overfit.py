"""Sanity check: memorise one fixed batch of random tokens.

uv run python -m train.overfit configs/overfit.toml
"""

import os
import sys
import time
import tomllib
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from model.gpt import GPT, GPTConfig


@dataclass(frozen=True)
class OverfitConfig:
    seed: int
    batch_size: int
    steps: int
    lr: float
    log_every: int
    target_loss: float
    model: GPTConfig


def load_config(path: str) -> OverfitConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return OverfitConfig(**{**raw, "model": GPTConfig(**raw["model"])})


def overfit(cfg: OverfitConfig, device: str) -> list[float]:
    """Train on one batch and return the loss before each step."""
    torch.manual_seed(cfg.seed)
    model = GPT(cfg.model).to(device)
    shape = (cfg.batch_size, cfg.model.context + 1)
    batch = torch.randint(cfg.model.vocab_size, shape).to(device)
    inputs, targets = batch[:, :-1], batch[:, 1:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0)

    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")
    losses = []
    for step in range(cfg.steps):
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(inputs)
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            print(f"step {step:4d}  loss {losses[-1]:.6f}", flush=True)
    return losses


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    cfg = load_config(sys.argv[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()
    losses = overfit(cfg, device)
    print(f"seconds {time.perf_counter() - start:.1f}")
    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    if losses[-1] > cfg.target_loss:
        sys.exit(f"FAIL: final loss {losses[-1]:.4f} is above {cfg.target_loss}")
    print("PASS")


if __name__ == "__main__":
    main()
