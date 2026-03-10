# MiniGPT-JAX 🧠

A GPT-style language model built and trained **from scratch** using JAX and Flax NNX.  
No pre-trained weights. No fine-tuning. Pure implementation.

---

## 📌 What is this?

This project implements a small Transformer-based language model trained on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.  
The goal was to deeply understand how LLMs work by building every component manually — from the attention mechanism to the training loop.

---

## 🏗️ Model Architecture

| Parameter | Value |
|---|---|
| Model type | GPT-style Transformer |
| Layers | 6 Transformer blocks |
| Embedding dim | 192 |
| Attention heads | 6 |
| Feed-forward dim | 512 |
| Max sequence length | 128 |
| Vocabulary size | 50,257 (GPT-2 tokenizer) |
| **Total parameters** | **~21 Million** |

---

## 🛠️ Tech Stack

- **JAX** — High-performance numerical computing
- **Flax NNX** — Neural network library
- **Optax** — Gradient-based optimization
- **Grain** — Efficient data loading pipeline (Google)
- **Tiktoken** — GPT-2 tokenizer
- **Orbax** — Model checkpointing
- **Gradio** — Interactive demo UI

---

## 📂 Project Structure

```
MiniGPT-JAX/
│
├── MiniGPT_Combined.ipynb   # Main notebook (L2 → L3 → L4 → L5)
└── README.md
```

The notebook is divided into 4 sections:

| Section | Content |
|---|---|
| **L2** | Model architecture (Embedding, TransformerBlock, MiniGPT) |
| **L3** | Data pipeline with Grain (tokenization, batching) |
| **L4** | Training loop with Optax AdamW + cosine LR schedule |
| **L5** | Inference + interactive Gradio demo |

---

## 🚀 How to Run

1. Open `MiniGPT_Combined.ipynb` in Google Colab
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Run all cells — dataset downloads automatically from HuggingFace
4. Training takes ~25-30 minutes on T4 GPU

---

## 📊 Training Details

- **Dataset:** TinyStories (100K stories subset)
- **Optimizer:** AdamW (weight decay: 0.01)
- **Learning rate:** Warmup cosine decay (peak: 3e-4)
- **Batch size:** 32
- **Epochs:** 3
- **Tokens seen:** ~400M

---

## 💬 Example Output

```
Prompt: "Once upon a time"
Output: "Once upon a time there was a little girl named Lily. 
She loved to play in the park near her house..."
```

---

## 📚 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al.
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [JAX Documentation](https://jax.readthedocs.io/)
- [Flax NNX Documentation](https://flax.readthedocs.io/)

---

## 👤 Author

**Caglayan**  
[LinkedIn]([https://www.linkedin.com/in/caglayan-dogan/]) • [GitHub]([https://github.com/CglynDogan])
