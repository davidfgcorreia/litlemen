# How small language models are built, and what that means for litlemen

Research date: 2026-12-20. `PLAN.md` is based on this.

## Short version

1. **Train about 100M parameters, not 30M.** One 10-hour night on this GPU gives a
   97M model about 1.2B tokens, or 12 tokens per parameter. nanochat measured about
   10.5 as the best ratio for its own architecture.
2. **Keep the 30M model as the test model.** It trains on 300M tokens in about 50
   minutes, so ideas can be tested with several seeds.
3. **Change the optimizer first.** Muon has the strongest independent evidence of any
   change here. Architecture tweaks are smaller and the sources disagree on them.
4. **Data matters as much as the model.** FineWeb-Edu clearly beats plain FineWeb in
   nanochat's tests.
5. **The research skill to learn is the ablation**: one change, equal tuning, several
   seeds, and a noise floor measured before the result is believed.

## What this GPU can do (measured)

RTX 5060 Laptop, 8 GB, PyTorch 2.16, bf16, AdamW, 16,384 vocabulary. Each figure is
the middle of three 3.5-second windows, which agreed within 2%. Data loading is not
included. Scripts and raw output are in `docs/bench/`.

| Model | Params | Context | Micro-batch | Tokens/s | Peak memory | Tokens in 10 h |
|---|---|---|---|---|---|---|
| 512 wide, 7 layers, not compiled | 30M | 512 | 8 | 73,300 | 1.95 GiB | 2.6B |
| 512 wide, 7 layers | 30M | 512 | 8 | 104,000 | 1.16 GiB | 3.7B |
| 512 wide, 7 layers | 30M | 512 | 64 | 102,800 | 6.08 GiB | 3.7B |
| 512 wide, 7 layers | 30M | 1024 | 16 | 98,800 | 3.27 GiB | 3.6B |
| 512 wide, 17 layers | 61M | 1024 | 16 | 46,500 | 6.96 GiB | 1.7B |
| **768 wide, 12 layers** | **97M** | 1024 | 8 | 32,800 | 4.57 GiB | 1.2B |
| 576 wide, 29 layers | 125M | 1024 | 4 | 23,700 | 4.55 GiB | 0.85B |

- **The limit is power, not memory.** The GPU sat at its 80 W cap in every run. A batch
  8 times larger used 5 times the memory for no extra speed.
- **So spare memory should buy a bigger model.** A larger batch can still be built with
  gradient accumulation.
- **`torch.compile` is free speed:** 42% faster with 40% less memory.
- **Muon costs little.** A step takes 31 ms longer than AdamW at 61M and 66 ms longer at
  97M. That adds about 4% and 7% at 32k tokens per step, and half that at 64k.
- The GPU reached 83 C. The runs were short, so a full night may be slower.

## What the research says

### Optimizer
- Stanford's comparison tuned ten optimizers fairly. Muon and SOAP were the fastest, but
  the gain over AdamW was 1.4x at 0.1B parameters and only 1.1x at 1.2B
  ([2509.02046](https://arxiv.org/abs/2509.02046)). We are at the favourable end.
- EPFL's 124M to 720M benchmark found D-Muon consistent in every setup, but ranked
  AdEMAMix and MARS highest at large scale ([2509.01440](https://arxiv.org/abs/2509.01440)).
- IMU-1 got 2.9% lower loss from NorMuon on a 70M model
  ([2602.02522](https://arxiv.org/abs/2602.02522)).
- Karpathy tried for a day to remove Muon from nanochat and could not.

### Architecture

| Idea | Evidence for | Evidence against | Verdict |
|---|---|---|---|
| QK-norm | Best single change in IMU-1 (-0.63% loss). Makes training far less sensitive to learning rate ([2309.14322](https://arxiv.org/abs/2309.14322)). Used by nanochat and modded-nanogpt | None found | Adopt |
| Value embeddings | nanochat: "helps a lot" at almost no compute cost | Adds many parameters, so needs memory | Test early |
| Deeper and thinner | MobileLLM at about 135M: average score 44.7 with 12 layers, 45.2 with 30 ([2402.14905](https://arxiv.org/abs/2402.14905)) | Small gain, and slower here | Test |
| ReLU² instead of SwiGLU | nanochat: better on every measure at two sizes | Most published models use SwiGLU | Test |
| Value residuals | IMU-1: -0.38% | One source, one run per result | Test |
| Attention gates | Qwen, on 1.7B and 15B models ([2505.06708](https://arxiv.org/abs/2505.06708)) | IMU-1: -0.05% alone. nanochat: no gain | Later |
| LayerNorm scaling | IMU-1: -0.36% | nanochat: did not help | Later |
| Weight averaging (EMA) | IMU-1: +0.014 average score | nanochat: did not help | Cheap, test at the end |
| Mixture of experts | Better per step in nanochat | Slower overall in nanochat | Skip |

The disagreements are the interesting part. They are questions this project can answer
at its own scale.

### Data
- nanochat's GPT-2-size model scored 0.2602 on FineWeb-Edu and 0.2241 on plain FineWeb.
- SmolLM2's 135M and 360M models worked best with one stage of consistently high-quality
  data, not several stages ([2502.02737](https://arxiv.org/abs/2502.02737)).
- FinePhrase (synthetic rewrites) beat the DCLM web baseline when mixed half and half
  with web text. Synthetic data alone was worse. That was at 1.2B parameters
  ([2604.13977](https://arxiv.org/abs/2604.13977)).
- Repeating data up to 4 times costs almost nothing
  ([2305.16264](https://arxiv.org/abs/2305.16264)), so 600M unique tokens can feed a
  1.2B-token run.
- **Licence warning.** ClimbMix cut nanochat's training time by 27%. NVIDIA's original is
  CC BY-NC 4.0 and "for research and development only", although a popular copy is tagged
  MIT. Do not use it in anything released or commercial. FineWeb, FineWeb-Edu and
  FinePhrase are tagged ODC-By.

### Tokenizer
A 2026 preprint found almost no quality difference between vocabulary sizes at about
100M, with 16k the best ([2608.11361](https://arxiv.org/abs/2608.11361)). It trained on
only 50M tokens, so this is weak evidence. 16k stays, since it also saves memory. Compare
tokenizers in bits per byte, never in loss.

### Schedule and batch size
- Warmup-stable-decay (WSD) holds the learning rate, then decays it at the end. One long
  run can then give results at several token budgets
  ([2404.06395](https://arxiv.org/abs/2404.06395)). EPFL found it the best schedule for Muon.
- The best batch size grows slowly with the token budget. nanochat's formula gives 262k
  tokens for its 42M model. We should sweep it, because its setup differs from ours.

## How researchers avoid fooling themselves

1. **Measure the noise first.** One scaling study put seed-to-seed spread near 0.002 for
   losses under 3, and higher above that ([2406.19146](https://arxiv.org/abs/2406.19146)).
   A 0.005 gain from one seed may be nothing.
2. **Tune both sides.** Stanford blames many inflated optimizer claims on weak baselines.
3. **Compare at the end of training.** Rankings can flip as the learning rate decays.
4. **Compare on time as well as steps.** nanochat rejected several ideas that won per step
   and lost per hour.
5. **Confirm winners at full size.** nanochat ran about 320 optimizer experiments, and
   settings tuned on its small model made the larger one worse.
6. **Compute and log loss in fp32.** Every loss in IMU-1's optimizer and schedule tables
   falls on the bf16 grid, where steps near 3 are 0.0156. Its "20% decay is best" result
   rests on gaps of 3 and 7 such steps, apparently from single runs. This is my own
   observation, not the paper's. Its tables also give two different baselines, 3.247 and
   3.297.

## Proposed new plan

**A. Trustworthy baseline.** Tokenizer, FineWeb-Edu shards, compiled training loop,
checkpoint and resume, bits per byte on held-out text. Run the 30M baseline on 5 seeds
and publish the noise floor.

**B. Ablations on the 30M model.** 300M tokens per run, 3 seeds per idea, about 2.5 hours
per idea. Each gets a one-paragraph prediction before it runs.
1. AdamW against Muon, with the learning rate tuned for both
2. QK-norm
3. Value embeddings
4. ReLU² against SwiGLU
5. Deep and thin against short and wide, at equal training time
6. FineWeb against FineWeb-Edu against FineWeb-Edu mixed with FinePhrase

**C. Scaling law.** Four sizes from about 10M to 100M. Predict the 97M model's loss
before training it.

**D. Main run.** About 97M parameters, 1024 context, one to three nights. Check the
prediction. Compare with GPT-2 small and Pythia-70M and 160M, and run BLiMP.

**E. Publish.** Model, code, every ablation including failures, and the write-up.

The spot-GPU stage and the real-user stage from the current plan can follow unchanged.

**What to expect.** A 135M model trained on 13B tokens on one data-centre GPU slightly
beat GPT-2 small on a six-task average, 0.415 to 0.395, and trailed SmolLM2-135M at 0.492
([2606.22189](https://arxiv.org/abs/2606.22189)). One night here is about a tenth of those
tokens. My guess is fluent text with weak facts, below GPT-2 small on most benchmarks.
The value is in the experiments.

## What I read

- **In full:** IMU-1, and the record table of
  [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
- **Most of it:** L20-Edu-135M, and nanochat's
  [experiment log](https://github.com/karpathy/nanochat/blob/master/dev/LOG.md).
- **Abstract and the sections cited:** the other papers linked above.
- **Downloaded but not read yet:** Qwen3, Gemma 3, OLMo 2, DCLM, FineWeb, Nemotron-CC,
  Chinchilla, Pythia, muP, Moonlight, TinyStories, Super Tiny Language Models.

PDFs are in `papers/`, which git ignores.
