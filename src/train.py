"""Train the mini-GPT on TinyShakespeare.

Features: 90/10 train/val split, AdamW, cosine LR schedule with linear
warmup (or a constant schedule, for comparison experiments), gradient
clipping, periodic validation, best-checkpoint saving, and a JSON metrics
log in results/.

Examples:
    python src/train.py                                  # main cosine run
    python src/train.py --schedule constant --max-iters 500 --run-name const_lr
"""

import argparse
import json
import math
import os
import time

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_lr(it, warmup, max_iters, lr, min_lr_ratio=0.1):
    """Linear warmup, then cosine decay to min_lr_ratio * lr."""
    if it < warmup:
        return lr * (it + 1) / warmup
    t = (it - warmup) / max(1, max_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * t))
    return lr * (min_lr_ratio + (1 - min_lr_ratio) * coeff)


@torch.no_grad()
def estimate_loss(model, data, batch_size, block_size, iters, device):
    model.eval()
    losses = []
    for _ in range(iters):
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + block_size + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="cosine_lr")
    ap.add_argument("--max-iters", type=int, default=1200)
    ap.add_argument("--eval-interval", type=int, default=200)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-iters", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "input.txt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)

    text = open(args.data, encoding="utf-8").read()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus {len(data):,} chars | vocab {tok.vocab_size} | "
          f"train {len(train_data):,} / val {len(val_data):,} tokens | device {device}")

    config = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                       n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(config).to(device)
    print(f"parameters: {model.num_params():,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([d[i:i + args.block_size] for i in ix]).to(device)
        y = torch.stack([d[i + 1:i + args.block_size + 1] for i in ix]).to(device)
        return x, y

    ckpt_dir = os.path.join(ROOT, "checkpoints")
    results_dir = os.path.join(ROOT, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"best_{args.run_name}.pt")

    history, best_val = [], float("inf")
    t0 = time.time()
    model.train()
    for it in range(args.max_iters + 1):
        lr_now = args.lr if args.schedule == "constant" else get_lr(
            it, args.warmup_iters, args.max_iters, args.lr, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr_now

        if it % args.eval_interval == 0 or it == args.max_iters:
            val = estimate_loss(model, val_data, args.batch_size, args.block_size,
                                args.eval_iters, device)
            tr = estimate_loss(model, train_data, args.batch_size, args.block_size,
                               args.eval_iters, device)
            rec = {"iter": it, "train_loss": round(tr, 4), "val_loss": round(val, 4),
                   "val_ppl": round(math.exp(val), 3), "lr": lr_now,
                   "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"iter {it:5d} | train {tr:.4f} | val {val:.4f} | "
                  f"ppl {math.exp(val):.2f} | lr {lr_now:.2e} | {rec['elapsed_s']}s", flush=True)
            if val < best_val:
                best_val = val
                torch.save({"model_state": model.state_dict(),
                            "config": vars(config),
                            "vocab": tok.chars,
                            "val_loss": val,
                            "iter": it}, ckpt_path)
        if it == args.max_iters:
            break

        x, y = get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    metrics = {"run_name": args.run_name,
               "config": {**vars(config), "params": model.num_params()},
               "training": {"max_iters": args.max_iters, "batch_size": args.batch_size,
                            "lr": args.lr, "schedule": args.schedule,
                            "warmup_iters": args.warmup_iters,
                            "weight_decay": args.weight_decay, "seed": args.seed},
               "best_val_loss": round(best_val, 4),
               "best_val_ppl": round(math.exp(best_val), 3),
               "final": history[-1],
               "total_time_s": round(time.time() - t0, 1),
               "history": history,
               "checkpoint": os.path.relpath(ckpt_path, ROOT)}
    out = os.path.join(results_dir, f"metrics_{args.run_name}.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f})")
    print(f"checkpoint -> {ckpt_path}\nmetrics -> {out}")


if __name__ == "__main__":
    main()
