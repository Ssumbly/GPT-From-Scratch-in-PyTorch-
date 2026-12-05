"""Evaluate a trained checkpoint on the held-out validation split.

Usage:
    python src/evaluate.py [--checkpoint checkpoints/best_cosine_lr.pt] [--eval-iters 100]
"""

import argparse
import math
import os

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = CharTokenizer(ckpt["vocab"])
    return model, tok, ckpt


@torch.no_grad()
def evaluate(model, data, batch_size, block_size, iters, device="cpu"):
    losses = []
    for _ in range(iters):
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + block_size + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "best_cosine_lr.pt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "input.txt"))
    ap.add_argument("--eval-iters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok, ckpt = load_checkpoint(args.checkpoint)
    text = open(args.data, encoding="utf-8").read()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    val_data = data[int(0.9 * len(data)):]
    loss, ppl = evaluate(model, val_data, batch_size=32,
                         block_size=model.config.block_size, iters=args.eval_iters)
    print(f"checkpoint: {args.checkpoint} (saved at iter {ckpt.get('iter')}, "
          f"val loss during training {ckpt.get('val_loss'):.4f})")
    print(f"validation loss: {loss:.4f}")
    print(f"validation perplexity: {ppl:.2f}")


if __name__ == "__main__":
    main()
