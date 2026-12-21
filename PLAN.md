# litlemen

## Goal
Learn how researchers build small language models by doing it: pretrain an
English model from scratch on one 8 GB laptop GPU, test each choice with
controlled experiments, and publish everything. Then make training survive
machine failures and solve one real user's problem.

The evidence behind this plan is in `docs/research.md`.

## Rules
- Every step ends with a demo, a measured result and a short write-up.
- Write the model and training loop by hand. Use libraries for the rest.
- Every run is reproducible from one config file and one command.
- Write down a prediction before each experiment.
- Change one thing at a time, tune both sides, use several seeds.
- Report bits per byte on held-out text, with loss computed in fp32.

## Budget
- Main run: three 10-hour nights, about 3.5B tokens at 97M parameters.
- Test runs: 30M parameters, 300M tokens, about 50 minutes each.

## A. Trustworthy baseline
- [x] GPT in PyTorch that overfits one batch
- [x] Tokenizer with a 16k vocabulary, trained on FineWeb-Edu
- [x] Token shards, with a held-out set that shares no document with training
- [x] Training loop: compiled, bf16, gradient accumulation, cosine, logging
- [x] Checkpoint and resume that matches an uninterrupted run
- [x] Near-duplicate check between held-out and training text
- [x] Learning rate sweep for the 30M baseline: 2e-3 (see docs/experiments.md)
- [x] Baseline on 5 seeds, to measure the noise: 1.1756 ± 0.0025 (see docs/experiments.md)

Done when: the seed-to-seed spread in bits per byte is known.

## B. Experiments on the 30M model
3 seeds each, about 2.5 hours per idea.
- [ ] AdamW against Muon, learning rate tuned for both
- [ ] QK-norm
- [ ] Value embeddings
- [ ] ReLU² against SwiGLU
- [ ] Deep and thin against short and wide, at equal training time
- [ ] FineWeb, FineWeb-Edu, and FineWeb-Edu mixed with FinePhrase
- [ ] Predicting several tokens at once for the first 30% (from GPT-X3-150M)

Done when: each idea has a prediction, a result with its spread, and a verdict.

## C. Scaling law
- [ ] Train four sizes from about 10M to 100M and fit loss against compute
- [ ] Use the fit to choose the main model size, between 97M and 125M or so
- [ ] Write down the predicted loss of the main run

## D. Main run
- [ ] Download enough FineWeb-Edu for 3.5B tokens
- [ ] Train for three nights
- [ ] Compare with the prediction
- [ ] Evaluate beside GPT-2 small, Pythia-70M and 160M, SmolLM2-135M and
      GPT-X3-150M, all in our own harness, plus BLiMP

Aim: get as close to GPT-2 small as possible.

## E. Publish
- [ ] Model, model card, code, and every experiment, failures included

## F. Scale and survive
- [ ] Multi-GPU training with DDP, then FSDP
- [ ] Kubernetes job on spot GPUs, set up with Terraform
- [ ] Save on shutdown notice, resume on a new machine automatically
- [ ] Regular checkpoints too, in case no notice arrives
- [ ] Grafana: loss, tokens/s, GPU use, cost
- [ ] Hard budget cap and automatic teardown

Done when:
- A video shows a machine being killed and training resuming
- Speedup, lost work and cost versus on-demand are all measured

## G. Ship it to a real user
- [ ] Find one person or business with a repetitive document task
- [ ] Write down their problem and today's time and error rate
- [ ] Build a test set of 100+ real examples, with permission, kept private
- [ ] Compare a hosted LLM, an open model and a fine-tuned open model
- [ ] Deploy: API, simple UI, access control, monitoring, human review of
      unsure cases

Done when:
- The user has used it for two weeks
- A one-page case study shows before and after numbers

Note: use an existing open model here. Our own model is too weak for real work.

## Layout
configs/  data/  model/  train/  eval/  infra/  serve/  docs/  tests/

## Not doing
Custom CUDA code, a chatbot UI, or competing with large models.
