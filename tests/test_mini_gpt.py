"""Tests for the tokenizer, causal masking, model shapes, and trainability."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import GPT, GPTConfig  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402

TEXT = "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer\n"


def small_config(vocab):
    return GPTConfig(vocab_size=vocab, block_size=32, n_layer=2, n_head=2, n_embd=32)


def test_tokenizer_roundtrip(tmp_path):
    tok = CharTokenizer.from_text(TEXT)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert tok.vocab_size == len(set(TEXT))
    p = tmp_path / "vocab.json"
    tok.save(str(p))
    tok2 = CharTokenizer.load(str(p))
    assert tok2.chars == tok.chars
    assert tok2.decode(tok2.encode(TEXT)) == TEXT


def test_forward_shape_and_loss():
    tok = CharTokenizer.from_text(TEXT)
    model = GPT(small_config(tok.vocab_size))
    x = torch.tensor([tok.encode(TEXT[:16])])
    logits, loss = model(x, x)
    assert logits.shape == (1, 16, tok.vocab_size)
    assert loss.ndim == 0 and loss.item() > 0


def test_causal_mask_no_future_leakage():
    """Changing future tokens must not change logits at earlier positions."""
    torch.manual_seed(0)
    tok = CharTokenizer.from_text(TEXT)
    model = GPT(small_config(tok.vocab_size))
    model.eval()
    ids = tok.encode(TEXT[:12])
    a = torch.tensor([ids])
    b_ids = ids.copy()
    # Replace the last 4 tokens with different, in-vocab token ids.
    b_ids[8:] = [(i + 1) % tok.vocab_size for i in ids[8:]]
    b = torch.tensor([b_ids])
    with torch.no_grad():
        logits_a, _ = model(a)
        logits_b, _ = model(b)
    # Positions before the edit (0..7) must be identical.
    assert torch.allclose(logits_a[0, :8], logits_b[0, :8], atol=1e-6)
    # And at least one later position should differ (sanity that inputs differ).
    assert not torch.allclose(logits_a[0, 8:], logits_b[0, 8:])


def test_tiny_overfit():
    """The model can drive loss down on one fixed batch — the training loop works."""
    torch.manual_seed(0)
    tok = CharTokenizer.from_text(TEXT)
    model = GPT(small_config(tok.vocab_size))
    ids = torch.tensor([tok.encode(TEXT[:32])])
    x, y = ids[:, :-1], ids[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(60):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5, f"loss did not drop enough: {losses[0]:.3f} -> {losses[-1]:.3f}"
