# GPT From Scratch in PyTorch — a character-level Transformer language model

A small GPT-style language model implemented **entirely from scratch in PyTorch** —
no `transformers` library, no prebuilt attention modules. Every piece (multi-head
causal self-attention, the tokenizer, the training loop, the LR schedule, the
evaluation harness) is written out explicitly in this repo, then actually trained
on TinyShakespeare on CPU and evaluated honestly.

The point of the project is depth over scale: a small model that I can explain
line by line, with real training curves, a controlled LR-schedule experiment,
and reproducible commands for everything below.

## Architecture

| Component | Choice |
|---|---|
| Model type | Decoder-only Transformer (GPT) |
| Parameters | **818,048** (embedding matrix counted once — the LM head is tied to it) |
| Layers (`n_layer`) | 4 |
| Attention heads (`n_head`) | 4 (head dim 32) |
| Embedding dim (`n_embd`) | 128 |
| Context length (`block_size`) | 128 characters |
| Vocabulary | 65 characters (character-level tokenizer) |
| Normalization | Pre-norm LayerNorm (before attention and MLP) |
| MLP | 128 → 512 → 128 with GELU |
| Attention | Single fused QKV projection, scaled dot-product, causal mask |
| Positional info | Learned positional embeddings |
| Output head | Tied to the token embedding matrix (weight tying) |

### How the pieces map to deep-learning fundamentals

- **Causal masking** (`src/model.py`): attention scores for future positions are
  set to `-inf` before the softmax, so position *i* can only depend on positions
  ≤ *i*. This is *tested*, not just asserted — `tests/` verifies that editing
  future tokens leaves earlier logits bit-identical.
- **Scaled dot-product attention**: scores are divided by √d_head so the softmax
  doesn't saturate as dimension grows.
- **Pre-norm residuals**: LayerNorm inside the residual path keeps gradients
  flowing in deeper stacks and makes training less LR-sensitive.
- **Weight tying**: sharing the embedding and output matrices cuts ~8k parameters
  here (vocab × n_embd) and usually helps small models.
- **Optimization**: AdamW (decoupled weight decay), linear-warmup + cosine LR
  decay, and global-norm gradient clipping at 1.0 — the standard modern recipe,
  implemented by hand in `src/train.py`.
- **Evaluation discipline**: a held-out 10% split that training never touches,
  validation loss reported as both cross-entropy and perplexity (exp(loss)).

## Dataset

**TinyShakespeare** — ~1.1 MB of Shakespeare text (1,115,394 characters,
65 unique characters), from Andrej Karpathy's char-rnn repo. Downloaded by
`data/prepare_data.py`; the corpus itself is gitignored (it's re-downloadable),
and a 400-character sample is in `data/sample.txt`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
pip install -r requirements.txt
python data/prepare_data.py     # download the corpus
```

## Train / Evaluate / Generate

```bash
python src/train.py                                   # main run: cosine LR, 1200 iters
python src/train.py --schedule constant --max-iters 500 --run-name constant_lr
python src/evaluate.py                                # val loss + perplexity of best checkpoint
python src/generate.py --prompt "To be, or not to be" --length 300 --temperature 0.8
python src/plot_loss.py                               # -> results/loss_curve.png
python -m pytest tests/                               # 4 tests
```

## Results (real runs, CPU)

<!-- RESULTS_TABLE -->
| Run | Schedule | Iters | Final train loss | Best val loss | Val perplexity |
|---|---|---|---|---|---|
| `cosine_lr` | warmup 50 + cosine decay, lr 3e-3 | 1200 | 1.4852 | **1.6733** | **5.33** |
| `constant_lr` | constant lr 3e-3 | 500 | 2.2067 | 2.2442 | 9.43 |
<!-- /RESULTS_TABLE -->

An independent re-evaluation of the cosine checkpoint (`src/evaluate.py`,
100 batches, different seed) gives val loss **1.6678 / perplexity 5.30**,
confirming the training-time numbers.

**Experiment takeaway (LR schedule):** the cosine run had already passed the
constant run's *final* result by iteration 400 (val 2.056 vs 2.244) and kept
improving as the LR decayed, ending at 1.673. Holding the LR at 3e-3 for the
whole run leaves the model bouncing around a worse minimum — decay matters,
even at this scale. Training took ~23 min (cosine) and ~11 min (constant) on
4 CPU threads.

![Loss curves](results/loss_curve.png)

For reference, an untrained model on a 65-character vocab starts at
loss ≈ ln(65) ≈ 4.17 (perplexity 65). Full per-interval metrics are in
`results/metrics_cosine_lr.json` and `results/metrics_constant_lr.json`.

### Sample generations (from the cosine checkpoint, seed 42)

<!-- SAMPLES -->
Prompt for all three: `To be, or not to be` (seed 42, top-k 40, 250 chars).

**Temperature 0.5** (conservative — most grammatical, most repetitive):
```
To be, or not to be with the hand her means
And me a sea state of the king of right:
And he mouch the am but the will the was of sould
For the speak of the hath had stand his for his to be.

CORIOLANUS:
My lord, nor lords for my speak.

DUKE VINCENTIO:
O, my lord, sir,
```

**Temperature 0.8**:
```
To be, or not to be witnes, shall her means
Corsent the sound pominess and third,
He wanter to comple and langedy the their
Of his in answerity by with the heaven;
And am his for his pyound beach his grace,
And not slare to to your sover'd son,
With the was find the se
```

**Temperature 1.1** (most diverse — and most unhinged):
```
To be, or not to behinhed,
And namede means and extator something,
As king, first.

VALINIA:
Sice GlouCKINCENTIO:
Willt you
Is has in ansk'd was bown it for time.
His parthman: peace tyrushy teal his grace,
And not slare to to your sover'd,--Your kinss,
Then with my is
```

Note what the model has genuinely learned: verse line lengths, speaker tags in
ALL CAPS followed by a colon, punctuation habits, and a large stock of real
words — while meaning, as expected at this scale, is mostly absent.
<!-- /SAMPLES -->

## Tests

```bash
python -m pytest tests/ -q
```

- Tokenizer encode/decode roundtrip + vocab save/load
- Causal mask: future-token edits don't change past logits
- Forward output shapes and scalar loss
- Tiny-overfit: the model drives loss down >50% on a fixed batch (the whole
  forward/backward/optimizer path works)

## Repository layout

```
src/model.py        GPT model (attention, blocks, weight tying, generation)
src/tokenizer.py    character-level tokenizer (build/encode/decode/save/load)
src/train.py        training loop, LR schedules, checkpointing, metrics JSON
src/evaluate.py     checkpoint loading + val loss / perplexity
src/generate.py     sampling CLI (temperature, top-k)
src/plot_loss.py    loss curves from metrics JSONs
data/prepare_data.py  TinyShakespeare download
tests/              pytest suite
checkpoints/        best checkpoint of the cosine run (3.6 MB, kept in git)
results/            metrics JSONs, training logs, loss_curve.png
MODEL_CARD.md       HuggingFace-style model card
upload_to_hub.py    optional HuggingFace upload (needs your own HF_TOKEN)
```

## Limitations

- **Small and character-level**: 0.82M parameters trained on CPU for ~23 minutes.
  Output is Shakespeare-*flavoured* — plausible words and speaker tags, frequent
  nonsense. It will not hold a conversation.
- **No BPE/subword tokenization**, so sequences are long and the model spends
  capacity on spelling.
- **Single short training run per config**; results are indicative, not a
  statistically rigorous ablation.
- Trained on one public-domain corpus; generations can echo its style and biases.

## Future work

- Byte-pair encoding tokenizer implemented from scratch, and a comparison at
  equal compute
- Longer training / larger config on GPU; track how val perplexity scales
- Mixed-precision training and `torch.compile` speed comparison
- Publish the checkpoint to HuggingFace Hub with `upload_to_hub.py`
