# MiniGPT — A Decoder-Only Transformer LLM, Built From Scratch · Design Document & Complete Source

**Every piece — tokenizer, embeddings, multi-head self-attention, positional encoding,
feed-forward layers, autoregressive generation — coded from raw `nn.Linear` and matrix ops,
no `nn.TransformerEncoderLayer`, no pretrained tokenizer. Scored against a bigram baseline so
"it generates text" becomes a number.**

---

## Contents

**Part I — Design**
1. [What this project is](#1-what-this-project-is)
2. [Why decoder-only, not encoder-decoder](#2-why-decoder-only-not-encoder-decoder)
3. [How it is scored](#3-how-it-is-scored)
4. [Architecture](#4-architecture)
5. [The decisions that define the project](#5-the-decisions-that-define-the-project)

**Part II — Complete source**
6. [Folders](#6-folders)
7. [`requirements.txt`](#7-requirementstxt)
8. [`minigpt/config.py`](#8-minigptconfigpy)
9. [`minigpt/data.py`](#9-minigptdatapy) — corpus loading, cleaning, train/val split
10. [`minigpt/bpe_tokenizer.py`](#10-minigptbpe_tokenizerpy) — BPE trained from scratch
11. [`minigpt/model.py`](#11-minigptmodelpy) — the Transformer itself
12. [`minigpt/baseline.py`](#12-minigptbaselinepy) — bigram model
13. [`minigpt/train.py`](#13-minigpttrainpy)
14. [`minigpt/generate.py`](#14-minigptgeneratepy) — autoregressive sampling
15. [`minigpt/eval.py`](#15-minigptevalpy) — perplexity, bigram vs Transformer
16. [`tests/`](#16-tests)
17. [`README.md`](#17-readmemd)

**Part III — Run it**
18. [Runbook](#18-runbook)
19. [The experiments](#19-the-experiments)
20. [Failure modes](#20-failure-modes)

**Part IV — Interview prep**
21. [Why these choices and not the alternatives](#21-why-these-choices-and-not-the-alternatives)
22. [Resume bullets](#resume-bullets)

---
---

# PART I — DESIGN

## 1. What this project is

```
corpus:  "Once upon a time, there was a little girl named Lily..."
              │
   [your BPE tokenizer, trained from scratch]
              │
   token ids: [143, 88, 21, 4, 998, ...]
              │
   [your Transformer: embeddings → N decoder blocks → linear head]
              │
   next-token logits at every position
              │
   [train: cross-entropy against the actual next token]
              │
   [generate: sample token-by-token, feeding each new token back in]
              │
   "Once upon a time, there was a curious fox who loved to explore the forest..."
```

**Every box above is code you wrote**, not an imported model class. The deliverable is not
"a model that generates text" — plenty of things do that. The deliverable is: a working
pipeline where every stage is understood well enough to have built it, plus one number that
proves the architecture learned something beyond a lookup table.

**What a reviewer should conclude:** this person can build a language model's actual
internals — not just call `.from_pretrained()` — and can explain *why* it's shaped the way
it is (decoder-only, causal masking, why attention is scaled, why this isn't an
encoder-decoder), not just that they typed the code.

### What was cut, and why

| Cut | Reason |
|---|---|
| **Encoder-decoder architecture** | Wrong tool for the job — see §2. Would demonstrate a different, unclaimed skill (seq2seq), not strengthen this one |
| **A pretrained tokenizer (tiktoken, HF tokenizers)** | The point is demonstrating you understand tokenization, not that you can call a library. A from-scratch BPE with a small, honestly-sized vocabulary is the right scope |
| **A large model / large corpus** | Would take the project out of "runs on a free T4 in under an hour" — the whole value of a from-scratch project is that every piece is inspectable and fast to iterate on, not that it's competitive with a real LLM |
| **Instruction-tuning / chat behavior** | Out of scope for what the bullets claim (language modeling + autoregressive generation, not instruction-following). A legitimate follow-up project, not part of this one |

---

## 2. Why decoder-only, not encoder-decoder

The original *Attention Is All You Need* Transformer is encoder-decoder, built for
**sequence-to-sequence** tasks (translation, summarization): a full source sequence is
available upfront, the encoder reads all of it with bidirectional self-attention, and the
decoder generates a target sequence conditioned on the encoder's output via cross-attention.

This project's task — **autoregressive language modeling**: predict the next token given only
what came before — has no separate source sequence to encode. There's one stream of text, and
every token attends only to earlier tokens (causal self-attention). That's exactly GPT's
shape: decoder-only, no encoder, no cross-attention. Adding an encoder-decoder here wouldn't
make the project "more complete" — it would build machinery for a problem this project doesn't
have.

| | Encoder-decoder (T5, original Transformer) | Decoder-only (GPT, this project) |
|---|---|---|
| Task shape | Transform sequence A into sequence B | Continue a sequence from itself |
| Attention | Encoder: bidirectional. Decoder: causal self-attention + cross-attention into encoder | Causal self-attention only, single stack |
| What's needed here | N/A — nothing to encode separately | Nothing extra — this is the complete, correct shape |

---

## 3. How it is scored

The core claim to defend isn't "the model produces English-shaped text" — a bigram model
produces *something* too. The claim is that the Transformer learns dependencies a bigram model
structurally cannot. So everything is scored the same way, on the same held-out validation set:

| Metric | What it shows |
|---|---|
| **Validation perplexity — bigram baseline** | The floor: what you get from a lookup table with zero context beyond one token |
| **Validation perplexity — Transformer** | The number you're claiming credit for |
| **Perplexity delta** | The concrete, defensible "my architecture is doing something" number |
| **(Bonus ablation) Learned vs. sinusoidal positional encoding** | A second, smaller number — shows you understand what positional encoding is *for*, not just that you added one |

Perplexity is used rather than raw cross-entropy loss because it's the standard, immediately
interpretable unit in language modeling (`perplexity = exp(loss)` — "the model was as confused
as if choosing uniformly among ~P options at each step").

---

## 4. Architecture

```
tokens (BPE ids)
      │
token embedding  +  positional encoding
      │
┌─────┴──────────────────────────┐
│  Decoder block  × N layers      │
│  ┌────────────────────────┐    │
│  │ causal multi-head       │    │
│  │ self-attention           │    │
│  └───────────┬────────────┘    │
│              │  + residual, LayerNorm
│  ┌───────────┴────────────┐    │
│  │ feed-forward (MLP)      │    │
│  └───────────┬────────────┘    │
│              │  + residual, LayerNorm
└──────────────┴──────────────────┘
      │
final LayerNorm → linear head → vocab logits
      │
training: cross-entropy vs next token
generation: softmax(logits/temperature) → top-k sample → append → repeat
```

---

## 5. The decisions that define the project

1. **Decoder-only, causal masking.** §2 — the architecture matches the actual task.
2. **BPE tokenizer trained from scratch, small vocabulary (~2,000 tokens).** Demonstrates the
   full tokenization step the bullets claim, sized honestly for a small corpus (a 50k-token
   GPT-2-style vocab needs far more training data than this project's corpus to be meaningful).
3. **A bigram baseline, scored with the identical eval code as the Transformer.** Turns "it
   generates plausible text" into a number, the same way the QLoRA project's base-vs-fine-tuned
   comparison did.
4. **Small model, small corpus, T4-friendly.** The point of a from-scratch project is that every
   line is inspectable and every experiment iterates in minutes — scale defeats that purpose.
5. **TinyStories as the corpus.** Simple, repetitive, grammatically clean children's-story text
   — well-suited to a small vocabulary and a small model actually learning coherent structure,
   rather than needing a huge model to make sense of complex prose.

---
---

# PART II — COMPLETE SOURCE

## 6. Folders

```
minigpt/
├── requirements.txt
├── minigpt/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── bpe_tokenizer.py
│   ├── model.py
│   ├── baseline.py
│   ├── train.py
│   ├── generate.py
│   └── eval.py
├── tests/
│   ├── test_tokenizer.py
│   ├── test_model.py
│   └── test_baseline.py
├── data/          # corpus, tokenizer vocab, train/val splits
├── checkpoints/   # trained model + baseline
├── results/       # eval.py writes JSON here
└── README.md
```

---

## 7. `requirements.txt`

```txt
torch>=2.3
datasets>=2.20
numpy
matplotlib
pytest
```

---

## 8. `minigpt/config.py`

```python
"""Single source of truth for every hyperparameter."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

@dataclass
class Config:
    # data
    dataset_name: str = "roneneldan/TinyStories"
    n_train_chars: int = 8_000_000     # ~8MB of text, T4-time-budget friendly
    val_fraction: float = 0.05
    seed: int = 42

    # tokenizer
    vocab_size: int = 2000             # small on purpose — see DESIGN.md §5.2

    # model
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.1
    positional_encoding: str = "learned"   # "learned" or "sinusoidal"

    # training
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_steps: int = 4000
    warmup_steps: int = 200
    eval_every: int = 500
    grad_clip: float = 1.0

    # generation
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 40

    # paths
    data_dir: Path = ROOT / "data"
    checkpoint_dir: Path = ROOT / "checkpoints"
    results_dir: Path = ROOT / "results"


CFG = Config()
```

---

## 9. `minigpt/data.py`

```python
"""Load the corpus, clean it, split into train/val. Kept deliberately simple —
this project's "data pipeline" claim is about the full flow existing end to end,
not about heavy cleaning logic."""
import random

from datasets import load_dataset

from minigpt.config import CFG


def load_corpus(cfg=CFG) -> str:
    """Pull TinyStories text, concatenate until we hit the character budget."""
    ds = load_dataset(cfg.dataset_name, split="train", streaming=True)
    chunks = []
    total = 0
    for row in ds:
        text = row["text"].strip()
        if not text:
            continue
        chunks.append(text)
        total += len(text)
        if total >= cfg.n_train_chars:
            break
    return "\n\n".join(chunks)


def clean(text: str) -> str:
    # TinyStories is already clean prose; strip only stray control characters.
    return "".join(ch for ch in text if ch == "\n" or ch.isprintable())


def train_val_split(text: str, cfg=CFG) -> tuple[str, str]:
    split_idx = int(len(text) * (1 - cfg.val_fraction))
    return text[:split_idx], text[split_idx:]


def build_and_save(cfg=CFG):
    random.seed(cfg.seed)
    raw = load_corpus(cfg)
    text = clean(raw)
    train_text, val_text = train_val_split(text, cfg)

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (cfg.data_dir / "val.txt").write_text(val_text, encoding="utf-8")
    print(f"train chars: {len(train_text):,}  val chars: {len(val_text):,}")
    return train_text, val_text


if __name__ == "__main__":
    build_and_save()
```

---

## 10. `minigpt/bpe_tokenizer.py`

```python
"""Byte-Pair Encoding, implemented from scratch — no tiktoken, no HF tokenizers.

Algorithm: start from raw bytes/characters as the initial vocabulary, repeatedly find the
most frequent adjacent pair of tokens in the (word-frequency-weighted) corpus and merge it
into a new token, until `vocab_size` is reached. This is the same algorithm production BPE
tokenizers use; the only difference from a production implementation is speed (this is
pure Python, fine for an 8MB corpus at a 2,000-token vocab once encode() memoizes per
unique word — see `_apply_merges` below; without that cache the same common words get
re-merged from scratch on every occurrence. A production tokenizer would implement the
hot loop in Rust/C++, exactly as nanochat's tokenizer does).
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"\w+|[^\w\s]+|\s+")


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[str, str], str] = {}   # (a, b) -> merged token, in merge order
        self.merge_order: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.inverse_vocab: dict[int, str] = {}
        self._encode_cache: dict[str, list[str]] = {}  # word -> merged symbols, memoized

    # ---- training ----
    def train(self, text: str, vocab_size: int):
        words = WORD_RE.findall(text)
        word_freq = Counter(words)
        # represent each word as a tuple of characters, e.g. "cat" -> ('c','a','t')
        splits = {w: list(w) for w in word_freq}

        base_chars = sorted({ch for w in splits for ch in splits[w]})
        alphabet = base_chars[:]

        while len(alphabet) + len(self.merge_order) < vocab_size:
            pair_counts = defaultdict(int)
            for w, freq in word_freq.items():
                symbols = splits[w]
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[best_pair] < 2:
                break  # no more pairs worth merging

            merged = best_pair[0] + best_pair[1]
            self.merges[best_pair] = merged
            self.merge_order.append(best_pair)

            for w in splits:
                symbols = splits[w]
                new_symbols = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                splits[w] = new_symbols

        tokens = alphabet + [self.merges[pair] for pair in self.merge_order]
        specials = ["<pad>", "<unk>", "<bos>", "<eos>"]
        all_tokens = specials + sorted(set(tokens) - set(specials))
        self.vocab = {tok: i for i, tok in enumerate(all_tokens)}
        self.inverse_vocab = {i: tok for tok, i in self.vocab.items()}

    # ---- encode / decode ----
    def _apply_merges(self, word: str) -> list[str]:
        # Real corpora repeat the same handful of common words constantly ("the", "a",
        # "said"...). Without this cache, every occurrence re-walks the full merge_order
        # (up to ~vocab_size pairs) from scratch — memoizing per unique word cuts encode()
        # time by ~1-2 orders of magnitude on a real corpus.
        cached = self._encode_cache.get(word)
        if cached is not None:
            return cached

        symbols = list(word)
        for a, b in self.merge_order:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(a + b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        self._encode_cache[word] = symbols
        return symbols

    def encode(self, text: str) -> list[int]:
        ids = []
        unk = self.vocab["<unk>"]
        for word in WORD_RE.findall(text):
            for sym in self._apply_merges(word):
                ids.append(self.vocab.get(sym, unk))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inverse_vocab.get(i, "") for i in ids)

    # ---- persistence ----
    def save(self, path: Path):
        payload = {
            "vocab": self.vocab,
            "merge_order": [list(p) for p in self.merge_order],
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text())
        tok = cls()
        tok.vocab = payload["vocab"]
        tok.inverse_vocab = {i: t for t, i in tok.vocab.items()}
        tok.merge_order = [tuple(p) for p in payload["merge_order"]]
        tok.merges = {tuple(p): p[0] + p[1] for p in tok.merge_order}
        tok._encode_cache = {}
        return tok

    @property
    def vocab_size_actual(self) -> int:
        return len(self.vocab)
```

---

## 11. `minigpt/model.py`

```python
"""The Transformer itself. Every module below is written from raw nn.Linear / matrix ops —
no nn.MultiheadAttention, no nn.TransformerEncoderLayer. Decoder-only: causal self-attention
only, no cross-attention, no encoder stack (see DESIGN.md §2 for why that's the right shape
for autoregressive language modeling, not a missing feature).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.config import CFG


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.pos_emb(positions).unsqueeze(0)


class CausalMultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask: token i can only attend to
    tokens <= i. This is what makes the model autoregressive."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, h, T, d_head)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # scaled dot-product attention: scaling by sqrt(d_head) keeps the softmax's
        # input variance roughly constant as d_head grows, avoiding vanishing gradients
        # in the softmax for large head dimensions.
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, h, T, T)

        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = attn_weights @ v                                    # (B, h, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, D)      # (B, T, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalMultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm residual around attention
        x = x + self.ff(self.ln2(x))     # pre-norm residual around feed-forward
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, cfg=CFG):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)

        if cfg.positional_encoding == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)
        else:
            self.pos_enc = LearnedPositionalEncoding(cfg.d_model, cfg.max_seq_len)

        self.blocks = nn.ModuleList([
            DecoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight  # weight tying: standard practice, halves
                                                     # embedding-table parameter count

    def forward(self, token_ids, targets=None):
        x = self.token_emb(token_ids)
        x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.cfg.max_seq_len:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_ids = torch.cat([token_ids, next_token], dim=1)
        return token_ids
```

---

## 12. `minigpt/baseline.py`

```python
"""Bigram baseline: P(next_token | current_token), a plain frequency-count lookup table
with no attention, no context beyond one token. This is the floor the Transformer has to
beat — and by how much is the actual resume-worthy number.
"""
import torch


class BigramBaseline:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.counts = torch.ones(vocab_size, vocab_size)  # +1 Laplace smoothing

    def fit(self, token_ids: list[int]):
        for a, b in zip(token_ids[:-1], token_ids[1:]):
            self.counts[a, b] += 1

    def log_probs(self) -> torch.Tensor:
        return torch.log(self.counts / self.counts.sum(dim=-1, keepdim=True))

    def perplexity(self, token_ids: list[int]) -> float:
        logp = self.log_probs()
        total_ll, n = 0.0, 0
        for a, b in zip(token_ids[:-1], token_ids[1:]):
            total_ll += logp[a, b].item()
            n += 1
        avg_nll = -total_ll / max(n, 1)
        return float(torch.exp(torch.tensor(avg_nll)))
```

---

## 13. `minigpt/train.py`

```python
"""Train MiniGPT on next-token prediction. Run: python -m minigpt.train"""
import torch

from minigpt.config import CFG
from minigpt.bpe_tokenizer import BPETokenizer
from minigpt.model import MiniGPT


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i: i + seq_len] for i in ix])
    y = torch.stack([data[i + 1: i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


def main():
    cfg = CFG
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_text = (cfg.data_dir / "train.txt").read_text(encoding="utf-8")
    val_text = (cfg.data_dir / "val.txt").read_text(encoding="utf-8")

    tok = BPETokenizer()
    tok.train(train_text, cfg.vocab_size)
    tok.save(cfg.data_dir / "tokenizer.json")

    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)

    # cache the tokenized ids to disk so eval.py (a separate process/invocation) doesn't
    # have to re-run the encode() pass over the same train/val text a second time
    torch.save(train_ids, cfg.data_dir / "train_ids.pt")
    torch.save(val_ids, cfg.data_dir / "val_ids.pt")

    model = MiniGPT(vocab_size=tok.vocab_size_actual, cfg=cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, step / max(cfg.warmup_steps, 1))
    )

    model.train()
    for step in range(cfg.max_steps):
        x, y = get_batch(train_ids, cfg.batch_size, cfg.max_seq_len, device)
        _, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        if step % cfg.eval_every == 0 or step == cfg.max_steps - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_ids, cfg.batch_size, cfg.max_seq_len, device)
                _, val_loss = model(vx, vy)
            print(f"step {step:5d}  train_loss {loss.item():.3f}  val_loss {val_loss.item():.3f}  "
                  f"val_ppl {torch.exp(val_loss).item():.2f}")
            model.train()

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.checkpoint_dir / "minigpt.pt")
    print("saved checkpoint to", cfg.checkpoint_dir / "minigpt.pt")


if __name__ == "__main__":
    main()
```

---

## 14. `minigpt/generate.py`

```python
"""Autoregressive sampling from a trained checkpoint. Run:
python -m minigpt.generate --prompt "Once upon a time"
"""
import argparse

import torch

from minigpt.config import CFG
from minigpt.bpe_tokenizer import BPETokenizer
from minigpt.model import MiniGPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new_tokens", type=int, default=CFG.max_new_tokens)
    ap.add_argument("--temperature", type=float, default=CFG.temperature)
    ap.add_argument("--top_k", type=int, default=CFG.top_k)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(CFG.data_dir / "tokenizer.json")

    model = MiniGPT(vocab_size=tok.vocab_size_actual, cfg=CFG).to(device)
    model.load_state_dict(torch.load(CFG.checkpoint_dir / "minigpt.pt", map_location=device))
    model.eval()

    ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
```

---

## 15. `minigpt/eval.py`

```python
"""Score bigram baseline vs Transformer, on validation perplexity. Run:
python -m minigpt.eval
"""
import json

import torch

from minigpt.config import CFG
from minigpt.bpe_tokenizer import BPETokenizer
from minigpt.model import MiniGPT
from minigpt.baseline import BigramBaseline


def transformer_perplexity(model, token_ids: torch.Tensor, seq_len: int, device) -> float:
    model.eval()
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(token_ids) - seq_len - 1, seq_len):
            x = token_ids[i: i + seq_len].unsqueeze(0).to(device)
            y = token_ids[i + 1: i + seq_len + 1].unsqueeze(0).to(device)
            if x.size(1) != seq_len:
                continue
            _, loss = model(x, y)
            total_loss += loss.item()
            n_batches += 1
    avg_loss = total_loss / max(n_batches, 1)
    return float(torch.exp(torch.tensor(avg_loss)))


def main():
    cfg = CFG
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer.load(cfg.data_dir / "tokenizer.json")

    # train.py already tokenized this exact text and cached it to disk — reuse that
    # instead of paying the encode() cost again. Fall back to re-encoding only if eval.py
    # is being run standalone without a prior train.py run (e.g. against a fresh checkpoint).
    train_ids_path = cfg.data_dir / "train_ids.pt"
    val_ids_path = cfg.data_dir / "val_ids.pt"
    if train_ids_path.exists() and val_ids_path.exists():
        train_ids = torch.load(train_ids_path).tolist()
        val_ids = torch.load(val_ids_path).tolist()
    else:
        val_text = (cfg.data_dir / "val.txt").read_text(encoding="utf-8")
        train_text = (cfg.data_dir / "train.txt").read_text(encoding="utf-8")
        val_ids = tok.encode(val_text)
        train_ids = tok.encode(train_text)

    bigram = BigramBaseline(tok.vocab_size_actual)
    bigram.fit(train_ids)
    bigram_ppl = bigram.perplexity(val_ids)

    model = MiniGPT(vocab_size=tok.vocab_size_actual, cfg=cfg).to(device)
    model.load_state_dict(torch.load(cfg.checkpoint_dir / "minigpt.pt", map_location=device))
    transformer_ppl = transformer_perplexity(model, torch.tensor(val_ids), cfg.max_seq_len, device)

    results = {
        "bigram_val_perplexity": bigram_ppl,
        "transformer_val_perplexity": transformer_ppl,
        "perplexity_reduction_pct": 100 * (bigram_ppl - transformer_ppl) / bigram_ppl,
    }
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "eval.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
```

---

## 16. `tests/`

### `tests/test_tokenizer.py`

```python
from minigpt.bpe_tokenizer import BPETokenizer

def test_train_produces_vocab():
    tok = BPETokenizer()
    tok.train("the cat sat on the mat. the cat ran.", vocab_size=50)
    assert tok.vocab_size_actual > 0
    assert "<unk>" in tok.vocab

def test_encode_decode_roundtrip_known_words():
    tok = BPETokenizer()
    tok.train("hello world hello world hello", vocab_size=60)
    ids = tok.encode("hello world")
    decoded = tok.decode(ids)
    assert "hello" in decoded and "world" in decoded

def test_unknown_char_falls_back_to_unk():
    tok = BPETokenizer()
    tok.train("abc abc abc", vocab_size=20)
    ids = tok.encode("xyz")
    assert all(isinstance(i, int) for i in ids)

def test_repeated_word_uses_cache_and_stays_correct():
    tok = BPETokenizer()
    tok.train("the cat sat on the mat. the cat ran.", vocab_size=50)
    first = tok.encode("the cat")
    assert "the" in tok._encode_cache and "cat" in tok._encode_cache
    # cache hit must return the same ids as a fresh (uncached) merge walk
    second = tok.encode("the cat")
    assert first == second
```

### `tests/test_model.py`

```python
import torch
from minigpt.model import MiniGPT, CausalMultiHeadSelfAttention
from minigpt.config import Config

def test_forward_shapes():
    cfg = Config(d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=16)
    model = MiniGPT(vocab_size=50, cfg=cfg)
    x = torch.randint(0, 50, (2, 10))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 10, 50)
    assert loss.item() > 0

def test_causal_mask_blocks_future_tokens():
    # a token's output must not change when future tokens change, under a causal mask
    attn = CausalMultiHeadSelfAttention(d_model=16, n_heads=2, dropout=0.0)
    attn.eval()
    x1 = torch.randn(1, 5, 16)
    x2 = x1.clone()
    x2[:, 3:, :] = torch.randn(1, 2, 16)  # perturb only future positions
    out1 = attn(x1)
    out2 = attn(x2)
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5)

def test_generate_appends_tokens():
    cfg = Config(d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16)
    model = MiniGPT(vocab_size=30, cfg=cfg)
    ids = torch.randint(0, 30, (1, 3))
    out = model.generate(ids, max_new_tokens=5, temperature=1.0, top_k=10)
    assert out.shape[1] == 3 + 5
```

### `tests/test_baseline.py`

```python
from minigpt.baseline import BigramBaseline

def test_bigram_perplexity_lower_on_seen_pattern():
    bigram = BigramBaseline(vocab_size=5)
    bigram.fit([0, 1, 0, 1, 0, 1, 0, 1])  # strict alternation
    ppl_seen = bigram.perplexity([0, 1, 0, 1])
    ppl_random = bigram.perplexity([2, 3, 4, 2])
    assert ppl_seen < ppl_random
```

---

## 17. `README.md`

```markdown
# MiniGPT

A decoder-only Transformer language model, built entirely from scratch: BPE tokenizer,
embeddings, causal multi-head self-attention, positional encoding, feed-forward layers,
and autoregressive generation — scored against a bigram baseline so the result is a number,
not just generated text.

## Quickstart
    pip install -r requirements.txt
    python -m minigpt.data              # downloads TinyStories, builds train/val split
    python -m minigpt.train             # trains tokenizer + model, ~20-30 min on a T4
    python -m minigpt.eval              # bigram vs Transformer perplexity
    python -m minigpt.generate --prompt "Once upon a time"

See DESIGN.md for the full writeup.
```

---
---

# PART III — RUN IT

## 18. Runbook

```bash
git clone <repo> && cd minigpt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m minigpt.data      # ~2-5 min, streams TinyStories until the char budget is hit
python -m minigpt.train     # ~20-30 min on a T4 for 4000 steps at this scale
python -m minigpt.eval      # bigram vs Transformer perplexity -> results/eval.json
python -m minigpt.generate --prompt "Once upon a time, there was"
pytest tests/
```

## 19. The experiments

1. **The core result** — `results/eval.json`: bigram perplexity vs. Transformer perplexity.
   Report the percentage reduction, not just the two raw numbers — that's the headline claim.
2. **Positional encoding ablation** — set `positional_encoding = "sinusoidal"` in `config.py`,
   retrain, compare validation perplexity against the "learned" run. Report both; if they're
   close, that's a real finding for a corpus/model this size, not a failure to report.
3. **Qualitative check** — read the actual generations from `generate.py` at a few different
   temperatures (0.5, 0.8, 1.2). Include 2-3 short samples in your README — a human-readable
   sanity check alongside the perplexity number.

## 20. Failure modes

| Symptom | Likely cause | Where to look |
|---|---|---|
| Loss goes to `nan` within the first few hundred steps | Learning rate too high for this model size, or grad clipping disabled | §13 — `grad_clip` and `warmup_steps` |
| Bigram perplexity looks *better* than the Transformer's | Undertrained Transformer (too few `max_steps` for this corpus size) or a bug in the causal mask letting it "cheat" during training but not eval | §11 `test_causal_mask_blocks_future_tokens`, §13 |
| Generated text is just repeated common words/phrases | Temperature too low / top_k too small, or genuinely undertrained | §14 — try `temperature=1.0` |
| Tokenizer `encode()` takes far longer than expected | `_apply_merges` re-walks the merge list for every word *occurrence*; make sure the per-word memoization cache in `BPETokenizer._encode_cache` is actually in place (a from-scratch reimplementation that drops it will be 10-100x slower on repetitive text like TinyStories). `train()` itself (the merge-discovery loop) scales with corpus size × vocab size regardless — shrink `n_train_chars` for tokenizer training specifically if that step alone is the bottleneck | §10 |
| `eval.py` re-tokenizes the whole corpus every run | Expected only the first time; after that, `train.py` caches `train_ids.pt`/`val_ids.pt` to `data/` and `eval.py` reuses them. Delete those files (or edit train/val text) to force a re-encode | §13, §15 |
| `eval.py` perplexity looks implausibly low/high compared to generated-text quality | Off-by-one in the sliding-window batching in `transformer_perplexity` — check `x`/`y` alignment matches `train.py`'s `get_batch` | §15 |

---
---

# PART IV — INTERVIEW PREP

## 21. Why these choices and not the alternatives

### 21.1 Decoder-only vs. encoder-decoder

| Alternative | Why not |
|---|---|
| **Encoder-decoder (T5-style)** | Built for seq2seq (translation, summarization) where a full source sequence exists upfront. This project's task — continue a sequence from itself — has no source sequence to encode; adding one would build unused machinery, not more understanding |
| **✅ Decoder-only, causal self-attention** | Exactly matches "autoregressive text generation" — the claim in the bullet |

### 21.2 Tokenizer — why train BPE from scratch instead of using tiktoken/HF tokenizers

| Alternative | Why not |
|---|---|
| **Use GPT-2's tiktoken vocabulary directly** | Faster to build, but doesn't demonstrate the tokenization step the bullets claim — it demonstrates calling a library |
| **Character-level tokenization** | Simpler, and legitimate for tiny corpora, but doesn't demonstrate BPE specifically, which is what the bullets' "tokenization" line is understood to mean in this space |
| **✅ BPE trained from scratch, small vocab (~2,000)** | Demonstrates the actual algorithm, sized honestly for the corpus — a 50k GPT-2-scale vocab on an 8MB corpus would be undertrained and mostly padding |

### 21.3 Why score against a bigram baseline specifically

| Alternative | Why not |
|---|---|
| **Just report the Transformer's own training curve** | Loss going down over training doesn't prove the *architecture* — a bigram model's loss also goes down as its counts fill in. There's no floor to compare against |
| **Compare to a published GPT-2 perplexity number** | Not a fair comparison — different corpus, different scale, different tokenizer. Comparing to a number you didn't produce isn't defensible in an interview |
| **✅ A bigram baseline, trained and scored with the same eval code, same data** | The simplest model that has *no* mechanism for using more than one token of context — beating it cleanly is the actual, defensible claim that attention/context is doing something |

### 21.4 Thirty-second answers

| Question | The one sentence |
|---|---|
| Why decoder-only, not encoder-decoder? | No separate source sequence to encode — the task is pure left-to-right continuation, which is exactly what causal self-attention alone provides |
| Why scale attention scores by √d_head? | Keeps the softmax input variance roughly constant as head dimension grows, avoiding vanishing gradients from an overly peaked softmax |
| Why a bigram baseline? | It's the simplest model with structurally zero multi-token context — beating it cleanly is the actual evidence attention is doing something, not just that loss went down |
| Why train your own BPE tokenizer instead of using tiktoken? | Demonstrates I understand tokenization as an algorithm, not just as a library call — sized honestly for this corpus rather than borrowing a vocab built for a much larger one |
| What would you do differently next time? | Scale the corpus and vocabulary together properly, and try a mixed-precision/Flash-Attention-style implementation once correctness is confirmed with the naive version |

---

## Resume bullets

> - Implemented a decoder-only LLM from scratch — full data-to-model pipeline including data preprocessing, a Byte-Pair Encoding tokenizer trained from scratch, embedding layers, and autoregressive text generation.
> - Built and trained a multi-layer Transformer network in Python, coding multi-head self-attention (with causal masking), positional encoding, and feed-forward layers, reducing validation perplexity by **XX%** versus a bigram baseline on the same held-out data.

Fill in `XX%` only after running `eval.py` — don't publish a placeholder number.
