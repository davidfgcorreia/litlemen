import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model.gpt import GPT, GPTConfig


def opt_time(dim, layers, ffn):
    m = GPT(GPTConfig(16384, 1024, dim, layers, dim // 64, ffn)).cuda()
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    mats = [p for n, p in m.named_parameters() if p.dim() == 2 and "embed" not in n]
    rest = [p for n, p in m.named_parameters() if p.dim() != 2 or "embed" in n]
    for name, opts in {
        "AdamW all": [torch.optim.AdamW(m.parameters(), fused=True)],
        "Muon+AdamW": [torch.optim.Muon(mats, lr=1e-3), torch.optim.AdamW(rest, fused=True)],
    }.items():
        for _ in range(5):
            [o.step() for o in opts]
        ts = []
        for _ in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(20):
                [o.step() for o in opts]
            torch.cuda.synchronize()
            ts.append(round((time.perf_counter() - t) / 20 * 1000, 1))
        print(f"{dim}x{layers} {name}: ms/step {ts}", flush=True)


opt_time(512, 17, 1344)
opt_time(768, 12, 2048)
