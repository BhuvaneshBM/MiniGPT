# MiniGPT

A decoder-only Transformer language model built from scratch in PyTorch: BPE tokenizer, embeddings, causal multi-head self-attention, positional encoding, feed-forward layers, and autoregressive generation. No `nn.TransformerEncoderLayer`, no pretrained tokenizer.

Scored against a bigram baseline on the same held-out set, so the claim is a number, not just generated text.

**71.4% validation perplexity reduction** vs. a bigram baseline (28.99 → 8.29) on a 5.3M-parameter model trained over 3.46M tokens of TinyStories.

---

## Results

| | Validation perplexity |
|---|---|
| Bigram baseline | 28.99 |
| **MiniGPT (this project)** | **8.29** |
| Reduction | **71.4%** |

Training (4,000 steps, batch size 64, sequence length 256):

| Step | Train loss | Val loss | Val perplexity |
|---|---|---|---|
| 0 | 167.00 | 167.80 | — |
| 500 | 3.62 | 3.70 | 40.57 |
| 1,000 | 3.26 | 3.23 | 25.32 |
| 2,000 | 2.63 | 2.67 | 14.51 |
| 3,000 | 2.35 | 2.32 | 10.14 |
| 3,999 | 2.07 | 2.12 | 8.35 |

The bigram is a Laplace-smoothed lookup table of `P(next token | current token)` — zero context beyond one token. Beating it is the evidence that attention is using more than a single previous token, not just that training loss went down.

Full numbers: [`results/eval.json`](results/eval.json), [`results/history.json`](results/history.json).

### Sample generation (`temperature=0.8`)

> Once upon a time, there was a little bear. Bob was a little boy named Tom, but he was very hungry high all the tree. Tom was sad because he wanted to eat something special.
>
> Tom ran to the garden and asked someone what

Lower temperature (0.5) is more grammatical and repetitive; higher (1.2) is more diverse and less coherent. That tradeoff is expected at this scale.

---

## Architecture

```
tokens (BPE ids)
      │
token embedding  +  learned positional encoding
      │
┌─────┴──────────────────────────┐
│  Decoder block  × 6 layers      │
│  pre-norm → causal MHA → residual
│  pre-norm → GELU MLP     → residual
└────────────────────────────────┘
      │
final LayerNorm → tied linear head → vocab logits
      │
train: cross-entropy vs next token
generate: softmax(logits / T) → top-k sample → append → repeat
```

| | |
|---|---|
| Corpus | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (~8M characters, 3.46M train tokens) |
| Tokenizer | BPE trained from scratch, vocab 2,004 |
| Model | 6 layers, `d_model=256`, 8 heads, `d_ff=1024`, seq len 256 |
| Parameters | 5,317,632 (weight-tied embeddings) |
| Optimizer | AdamW, lr `3e-4`, 200-step warmup, grad clip 1.0 |
| Generation | temperature 0.8, top-k 40 |

Decoder-only, not encoder-decoder: the task is left-to-right continuation, so there is no separate source sequence to encode and no cross-attention to add.

---

## Why these choices

| Decision | Alternative | Why not |
|---|---|---|
| Decoder-only, causal mask | Encoder-decoder (T5 / original Transformer) | Built for seq2seq. This task has one stream of text; causal self-attention is the complete shape |
| BPE from scratch, vocab ~2k | tiktoken / HF tokenizers, or a 50k GPT-2 vocab | The point is the algorithm, sized for this corpus — a 50k vocab on 8MB of text would be mostly unused |
| Bigram baseline, same eval, same data | Report only the Transformer's training curve, or compare to published GPT-2 numbers | Loss going down does not prove the architecture. A published GPT-2 number is a different corpus, scale, and tokenizer |
| Learned positional encoding | Sinusoidal | Both are implemented; learned is the default. An optional ablation retrains with sinusoidal |
| TinyStories, T4-scale | A large corpus / large model | The value of a from-scratch project is that every line is inspectable and experiments iterate in minutes |

---

## Repository

```
minigpt/
├── minigpt.ipynb          # full pipeline: data → tokenizer → model → train → eval → generate
├── DESIGN_minigpt.md      # design writeup, alternatives, interview notes
├── data/
│   ├── train.txt          # TinyStories train split
│   ├── val.txt            # held-out validation split
│   └── tokenizer.json     # trained BPE vocab + merge order
└── results/
    ├── eval.json          # bigram vs Transformer perplexity
    └── history.json       # loss / perplexity by step
```

---

## Running it

GPU recommended (a T4 is enough). Training takes roughly 20–30 minutes on a T4; tokenizer training is pure Python and takes a few minutes.

**Colab:** `Runtime → Change runtime type → T4 GPU`, then open `minigpt.ipynb`.

**Kaggle:** enable GPU in notebook settings, then run the notebook top to bottom.

**Local:**

```bash
pip install torch datasets matplotlib
jupyter notebook minigpt.ipynb
```

Run cells in order. Section 5 trains and writes a checkpoint; section 7 writes `results/eval.json`; section 8 generates samples.

Dependencies: `torch`, `datasets`, `matplotlib`.

---

## Limitations

This is a small model trained on a small, grammatically simple corpus, sized to run on a free-tier T4 in under an hour. The value is that every component is inspectable, not that it competes with a production LLM.

The validation set is used both as the training-time eval signal and as the final perplexity comparison — there is no separate held-out test set. Generations are story-shaped and locally grammatical, but they still drift, mix characters, and drop coherence over longer samples.

See [`DESIGN_minigpt.md`](DESIGN_minigpt.md) for the full design, failure modes, and interview notes.
