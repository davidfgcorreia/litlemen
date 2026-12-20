"""Pretrain a model. Rerun the same command to resume an interrupted run.

uv run python -m train.pretrain configs/baseline.toml [--seed N] [--lr X] [--out DIR]
"""

import argparse
import json
import math
import os
import signal
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from model.gpt import GPT, GPTConfig
from train.batches import Batches


@dataclass(frozen=True)
class TrainConfig:
    data: str
    seed: int
    compile: bool
    train_tokens: int
    batch_size: int
    micro_batch: int
    lr: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    grad_clip: float
    log_every: int
    eval_every: int
    eval_batches: int
    final_eval_batches: int
    checkpoint_every: int
    model: GPTConfig

    def __post_init__(self):
        if self.batch_size % self.micro_batch:
            raise ValueError("batch_size must be a multiple of micro_batch")

    @property
    def steps(self) -> int:
        return self.train_tokens // (self.batch_size * self.model.context)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.steps - self.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return self.lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * cosine)


def load_config(path: str) -> TrainConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return TrainConfig(**{**raw, "model": GPTConfig(**raw["model"])})


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.Optimizer:
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    vectors = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": matrices, "weight_decay": cfg.weight_decay},
        {"params": vectors, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), fused=True)


def token_losses(model: GPT, inputs: Tensor, targets: Tensor) -> Tensor:
    """Cross-entropy of every target token, computed in fp32."""
    with torch.autocast(inputs.device.type, dtype=torch.bfloat16):
        logits = model(inputs)
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")


class Trainer:
    def __init__(self, cfg: TrainConfig, out: Path, device: str):
        self.cfg, self.out, self.device = cfg, out, device
        torch.manual_seed(cfg.seed)
        self.model = GPT(cfg.model).to(device)
        self.optimizer = make_optimizer(self.model, cfg)
        self.losses = torch.compile(token_losses) if cfg.compile else token_losses
        data, context = Path(cfg.data), cfg.model.context
        self.train_batches = Batches(data / "train.bin", context, cfg.batch_size, cfg.seed)
        self.val_batches = Batches(data / "val.bin", context, cfg.micro_batch, None)
        self.token_bytes = torch.from_numpy(np.load(data / "token_bytes.npy")).to(device)
        self.step = 0
        self.stop_requested = False

        out.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path, self.log_path = out / "checkpoint.pt", out / "log.jsonl"
        if self.checkpoint_path.exists():
            self.resume()
        else:
            (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
            self.log_path.write_text("")

    def save(self):
        """Write to a temporary file first, so a crash never leaves a broken checkpoint."""
        state = {
            "config": asdict(self.cfg),
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        partial = self.checkpoint_path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(self.checkpoint_path)

    def resume(self):
        state = torch.load(self.checkpoint_path, map_location=self.device)
        if state["config"] != asdict(self.cfg):
            raise ValueError(f"{self.out} holds a run with a different config")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        entries = [json.loads(line) for line in self.log_path.read_text().splitlines()]
        kept = [e for e in entries if e["step"] <= self.step]
        self.log_path.write_text("".join(json.dumps(e) + "\n" for e in kept))
        print(f"resumed at step {self.step}", flush=True)

    def log(self, **entry: float):
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"step": self.step, **entry}) + "\n")
        print(f"step {self.step}/{self.cfg.steps} {entry}", flush=True)

    @torch.no_grad()
    def bits_per_byte(self, batches: int) -> float:
        """Held-out loss per byte of text. End-of-text tokens are not scored."""
        nats = torch.zeros((), dtype=torch.float64, device=self.device)
        total_bytes = torch.zeros((), dtype=torch.int64, device=self.device)
        for i in range(min(batches, self.val_batches.per_epoch)):
            inputs, targets = (t.to(self.device) for t in self.val_batches[i])
            sizes = self.token_bytes[targets.flatten()]
            nats += (self.losses(self.model, inputs, targets) * (sizes > 0)).double().sum()
            total_bytes += sizes.sum()
        return (nats / total_bytes / math.log(2)).item()

    def train_step(self) -> Tensor:
        cfg = self.cfg
        for group in self.optimizer.param_groups:
            group["lr"] = cfg.lr_at(self.step)
        inputs, targets = (t.to(self.device) for t in self.train_batches[self.step])
        parts = cfg.batch_size // cfg.micro_batch
        total = torch.zeros((), device=self.device)
        for x, y in zip(inputs.chunk(parts), targets.chunk(parts), strict=True):
            loss = self.losses(self.model, x, y).mean() / parts
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step += 1
        return total

    def run(self) -> bool:
        """Train to the end, or until a stop is requested. Return True when finished."""
        cfg = self.cfg
        tokens_per_step = cfg.batch_size * cfg.model.context
        started, since = time.perf_counter(), self.step
        while self.step < cfg.steps and not self.stop_requested:
            loss = self.train_step()
            if self.step % cfg.log_every == 0:
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"loss is {value} at step {self.step}")
                elapsed = time.perf_counter() - started
                speed = round((self.step - since) * tokens_per_step / elapsed)
                self.log(loss=value, tokens_per_second=speed)
                started, since = time.perf_counter(), self.step
            if self.step < cfg.steps and self.step % cfg.eval_every == 0:
                self.log(val_bpb=self.bits_per_byte(cfg.eval_batches))
                started, since = time.perf_counter(), self.step
            if self.step % cfg.checkpoint_every == 0:
                self.save()
                started, since = time.perf_counter(), self.step
        self.save()
        if self.step < cfg.steps:
            print(f"stopped and saved at step {self.step}", flush=True)
            return False
        self.log(final_val_bpb=self.bits_per_byte(cfg.final_eval_batches))
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--train-tokens", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    names = ("seed", "lr", "train_tokens")
    overrides = {n: getattr(args, n) for n in names if getattr(args, n) is not None}
    cfg = replace(load_config(args.config), **overrides)
    suffix = "".join(f"-{name}{value}" for name, value in overrides.items())
    out = args.out or Path("runs") / (Path(args.config).stem + suffix)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    trainer = Trainer(cfg, out, "cuda" if torch.cuda.is_available() else "cpu")

    def request_stop(*_):
        trainer.stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    trainer.run()


if __name__ == "__main__":
    main()
