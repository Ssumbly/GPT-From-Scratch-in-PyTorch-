"""Generate text from a trained checkpoint.

Usage:
    python src/generate.py --prompt "To be, or not to be" --length 300 --temperature 0.8 --top-k 40
"""

import argparse
import os

import torch

from evaluate import load_checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "best_cosine_lr.pt"))
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok, _ = load_checkpoint(args.checkpoint)
    prompt = args.prompt.replace("\\n", "\n")
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = model.generate(ids, args.length, temperature=args.temperature,
                         top_k=args.top_k if args.top_k > 0 else None)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
