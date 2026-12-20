import json
import math
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from train.batches import Batches

CONFIG = """
data = "{data}"
seed = 0
compile = false
train_tokens = {tokens}
batch_size = 4
micro_batch = 2
lr = 1e-3
min_lr_ratio = 0.01
warmup_steps = 10
weight_decay = 0.1
grad_clip = 1.0
log_every = 1
eval_every = 50
eval_batches = 4
final_eval_batches = 8
checkpoint_every = 70
[model]
vocab_size = 64
context = 32
dim = 32
layers = 2
heads = 4
ffn_dim = 64
"""
STEPS = 400


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    root = tmp_path_factory.mktemp("pretrain")
    rng = np.random.default_rng(0)
    rng.integers(0, 8, 20_000).astype(np.uint16).tofile(root / "train.bin")
    rng.integers(0, 8, 4_000).astype(np.uint16).tofile(root / "val.bin")
    np.save(root / "token_bytes.npy", np.array([0] + [2] * 63))
    path = root / "tiny.toml"
    path.write_text(CONFIG.format(data=root, tokens=STEPS * 4 * 32))
    return path


def start(config, out):
    command = [sys.executable, "-m", "train.pretrain", str(config), "--out", str(out)]
    return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)


def results(out):
    entries = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    for entry in entries:
        entry.pop("tokens_per_second", None)
    return entries, torch.load(out / "checkpoint.pt", map_location="cpu")


@pytest.fixture(scope="module")
def uninterrupted(config, tmp_path_factory):
    out = tmp_path_factory.mktemp("full")
    process = start(config, out)
    process.communicate()
    assert process.returncode == 0
    return results(out)


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGKILL])
def test_killed_run_resumes_to_the_same_result(config, uninterrupted, tmp_path, stop):
    process = start(config, tmp_path)
    for line in process.stdout:
        if line.startswith("step 100/"):
            process.send_signal(stop)
            break
    process.communicate()
    assert torch.load(tmp_path / "checkpoint.pt")["step"] < STEPS

    again = start(config, tmp_path)
    output, _ = again.communicate()
    assert again.returncode == 0
    assert "resumed at step" in output

    log, state = results(tmp_path)
    full_log, full_state = uninterrupted
    assert log == full_log
    assert all(torch.equal(state["model"][k], v) for k, v in full_state["model"].items())


def test_learns_the_entropy_of_random_tokens(uninterrupted):
    # 8 equally likely tokens cost 3 bits each, and each scored token covers 2 bytes.
    log, _ = uninterrupted
    assert log[-1]["final_val_bpb"] == pytest.approx(math.log2(8) / 2, rel=0.03)


def test_an_epoch_visits_every_window_once_in_a_seeded_order(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(10 * 12 + 1, dtype=np.uint16).tofile(path)

    def starts(seed, epoch):
        batches = Batches(path, context=10, batch_size=3, seed=seed)
        steps = range(epoch * 4, epoch * 4 + 4)
        return [int(x) for step in steps for x in batches[step][0][:, 0]]

    assert sorted(starts(0, 0)) == list(range(0, 120, 10))
    assert starts(0, 0) == starts(0, 0)
    assert starts(0, 0) != starts(0, 1)
    assert starts(0, 0) != starts(1, 0)
    inputs, targets = Batches(path, 10, 3, 0)[0]
    assert torch.equal(inputs + 1, targets)
