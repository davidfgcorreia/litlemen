import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def one(c):
    from model.gpt import GPT, GPTConfig

    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=16384,
        context=c["ctx"],
        dim=c["dim"],
        layers=c["layers"],
        heads=c["dim"] // 64,
        ffn_dim=c["ffn"],
    )
    m = GPT(cfg).cuda()
    n = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)

    def lossf(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = m(x)
        return F.cross_entropy(l.float().flatten(0, 1), y.flatten())

    f = torch.compile(lossf) if c["compile"] else lossf
    B = c["tok"] // c["ctx"]
    b = torch.randint(16384, (B, c["ctx"] + 1), device="cuda")
    x, y = b[:, :-1], b[:, 1:]

    def step():
        f(x, y).backward()
        opt.step()
        opt.zero_grad()

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    rates = []
    for _ in range(3):
        t = time.perf_counter()
        k = 0
        while time.perf_counter() - t < 3.5:
            step()
            step()
            torch.cuda.synchronize()
            k += 2
        rates.append(k * B * c["ctx"] / (time.perf_counter() - t))
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(
        json.dumps(
            {
                "params": round(n / 1e6, 1),
                "B": B,
                "tok_s": [round(r) for r in rates],
                "peak": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                "smi": smi,
            }
        )
    )


if len(sys.argv) > 1:
    one(json.loads(sys.argv[1]))
    sys.exit()
shapes = [(512, 7, 1344), (512, 17, 1344), (768, 12, 2048), (576, 29, 1536)]
runs = [
    {"dim": 512, "layers": 7, "ffn": 1344, "ctx": 512, "compile": c, "tok": t}
    for c, t in [(False, 4096), (True, 4096), (True, 32768)]
]
for d, l, h in shapes:
    runs += [
        {"dim": d, "layers": l, "ffn": h, "ctx": 1024, "compile": True, "tok": t}
        for t in (8192, 16384, 32768)
    ]
start = time.time()
oom = set()
for c in runs:
    key = (c["dim"], c["layers"], c["ctx"])
    if key in oom:
        continue
    if time.time() - start > 510:
        print("TIME BUDGET: skipped", c)
        continue
    r = subprocess.run(
        [sys.executable, __file__, json.dumps(c)], check=False, capture_output=True, text=True
    )
    out = r.stdout.strip()
    if r.returncode:
        out = "OOM" if "OutOfMemory" in r.stderr else r.stderr[-600:]
        oom.add(key)
    print(
        f"{c['dim']}x{c['layers']} ctx{c['ctx']} tok{c['tok']} compile={c['compile']}: {out}",
        flush=True,
    )
print("total s", round(time.time() - start))
