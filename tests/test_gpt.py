import math

import pytest
import torch
import torch.nn.functional as F

from model.gpt import GPT, GPTConfig, apply_rope, rope_table
from train.overfit import load_config

TINY = GPTConfig(vocab_size=64, context=16, dim=32, layers=2, heads=4, ffn_dim=64)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_stage_1_size_and_starting_loss():
    cfg = load_config("configs/overfit.toml").model
    model = GPT(cfg)
    assert cfg.context == 512
    assert sum(p.numel() for p in model.parameters()) == pytest.approx(30e6, rel=0.05)

    tokens = torch.randint(cfg.vocab_size, (2, cfg.context + 1))
    with torch.no_grad():
        logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    assert loss.item() == pytest.approx(math.log(16384), abs=0.3)


def test_a_token_affects_only_its_own_and_later_positions():
    model = GPT(TINY)
    tokens = torch.randint(TINY.vocab_size, (1, TINY.context))
    changed = tokens.clone()
    changed[0, 8] = (changed[0, 8] + 1) % TINY.vocab_size
    before, after = model(tokens), model(changed)
    assert torch.equal(before[:, :8], after[:, :8])
    assert (before[:, 8:] != after[:, 8:]).any(-1).all()


def test_rope_attention_scores_depend_only_on_distance():
    table = rope_table(head_dim=8, context=32, base=10000.0)
    q, k = torch.randn(8), torch.randn(8)
    scores = apply_rope(q.expand(32, 8), table) @ apply_rope(k.expand(32, 8), table).T
    for distance in (0, 1, 5):
        diagonal = scores.diagonal(-distance)
        torch.testing.assert_close(diagonal, diagonal[:1].expand_as(diagonal))
    assert not torch.isclose(scores[5, 5], scores[5, 0])


def test_rejects_input_longer_than_the_context():
    with pytest.raises(ValueError):
        GPT(TINY)(torch.zeros(1, TINY.context + 1, dtype=torch.long))
