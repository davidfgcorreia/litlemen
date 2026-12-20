"""Continue a prompt with a trained checkpoint.

uv run python -m train.sample runs/baseline "The water cycle"
"""

import argparse
from pathlib import Path

import torch

from data.tokenizer import EOT_ID, load_tokenizer
from model.gpt import GPT, GPTConfig


@torch.no_grad()
def generate(model: GPT, tokens: list[int], count: int, temperature: float, top_k: int):
    device = model.embed.weight.device
    for _ in range(count):
        window = torch.tensor([tokens[-model.cfg.context :]], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(window)[0, -1].float()
        values, ids = logits.topk(top_k)
        token = ids[torch.multinomial((values / temperature).softmax(0), 1)].item()
        if token == EOT_ID:
            break
        tokens = [*tokens, token]
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.run / "checkpoint.pt", map_location=device)
    model = GPT(GPTConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    tokenizer = load_tokenizer(Path(state["config"]["data"]) / "tokenizer.json")
    torch.manual_seed(args.seed)
    prompt = [EOT_ID, *tokenizer.encode(args.prompt).ids]
    tokens = generate(model, prompt, args.count, args.temperature, args.top_k)
    print(tokenizer.decode(tokens))


if __name__ == "__main__":
    main()
