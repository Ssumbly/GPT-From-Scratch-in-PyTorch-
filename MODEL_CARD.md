---
language: en
license: mit
library_name: pytorch
tags:
  - text-generation
  - gpt
  - from-scratch
  - educational
datasets:
  - tinyshakespeare
metrics:
  - perplexity
---

# GPT From Scratch in PyTorch — a character-level GPT built from scratch

A 0.82M-parameter decoder-only Transformer implemented from scratch in PyTorch
(no `transformers` library), trained at character level on TinyShakespeare.
It exists to demonstrate — and let anyone inspect — the full language-model
pipeline: tokenizer, causal attention, training loop, LR schedule, evaluation.

## Model description

- **Architecture**: GPT-style decoder-only Transformer; 4 pre-norm blocks,
  4 attention heads, embedding dim 128, context 128 characters, learned
  positional embeddings, GELU MLP, weight-tied output head.
- **Parameters**: 818,048
- **Vocabulary**: 65 characters (character-level tokenizer, vocab shipped in
  the checkpoint)
- **Training**: AdamW (lr 3e-3, weight decay 0.1), 50-step linear warmup +
  cosine decay, gradient clipping 1.0, batch 32, 1,200 iterations on CPU.

## Results

<!-- METRICS -->
- Validation loss (held-out 10% split): **1.6733** at end of training;
  **1.6678** on independent re-evaluation (100 batches, different seed)
- Validation perplexity: **5.33** (5.30 on re-evaluation)
- Baseline (untrained, uniform over 65 chars): loss 4.17, perplexity 65
- Comparison run (constant LR, 500 iters): val loss 2.2442, perplexity 9.43
<!-- /METRICS -->

## Intended use

Education and portfolio demonstration: reading a complete, small LM
implementation; experimenting with sampling temperature/top-k; reproducing
the training run. **Not** intended for production text generation, factual
answers, or any downstream decision-making.

## Limitations

- Character-level and tiny: output mimics Shakespearean surface style but is
  frequently incoherent beyond a few words.
- Trained only on public-domain Shakespeare; style, vocabulary and biases of
  that corpus carry into generations.
- Single training run per configuration; metrics are from one seed.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python data/prepare_data.py
python src/train.py            # writes checkpoints/best_cosine_lr.pt
python src/evaluate.py
python src/generate.py --prompt "To be, or not to be" --temperature 0.8
```

Full code, tests and experiment logs: see the project repository README.
