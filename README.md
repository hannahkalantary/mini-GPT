# LLM Training Framework

A minimal, modular PyTorch framework for training decoder-only language models.
Designed around clean abstractions so every component can be replaced
independently without touching unrelated code.

---

## Project structure

```
llm_framework/
├── train.py                    # entry point — wires all components
├── config.py                   # ModelConfig and TrainConfig dataclasses
│
├── data/
│   ├── base.py                 # BaseDataset (ABC)
│   ├── text_dataset.py         # map-style dataset from a local .txt file
│   └── streaming_dataset.py    # iterable dataset for RedPajama (HF datasets)
│
├── model/
│   ├── attention.py            # CausalSelfAttention (from scratch)
│   └── transformer.py          # FeedForward, TransformerBlock, DecoderOnlyTransformer
│
├── loss/
│   ├── base.py                 # BaseLoss (ABC)
│   └── cross_entropy.py        # next-token cross-entropy
│
├── trainer/
│   ├── base.py                 # BaseTrainer (ABC)
│   └── lm_trainer.py           # LMTrainer — warmup + cosine LR, grad clip, checkpoints
│
├── loggers/
│   ├── base.py                 # BaseLogger (ABC)
│   └── console.py              # stdout + optional file logger
│
└── requirements.txt
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python ≥ 3.10.

---

## Data

Place any plain UTF-8 text file at `data/train.txt` and update `TrainConfig.data_path`
if needed. The dataset tokenises the whole file once with the GPT-2 BPE tokenizer
(`tiktoken`) and splits it into fixed-length chunks.

To use **RedPajama-Data-V2** instead:

```bash
pip install datasets
```

Then in `train.py`, replace the dataset lines:

```python
# before
from data.text_dataset import TextDataset
dataset = TextDataset(file_path=train_cfg.data_path, seq_len=train_cfg.seq_len)

# after
from data.streaming_dataset import RedPajamaStreamingDataset
dataset = RedPajamaStreamingDataset(seq_len=train_cfg.seq_len)
```

No other changes required — the trainer only sees a DataLoader.

---

## Running

```bash
python train.py
```

Checkpoints are saved to `checkpoints/` every `eval_interval` steps.
Logs are written to stdout and `train.log`.

---

## Model size

Default `ModelConfig` (d_model=768, n_heads=12, n_layers=12):

| Component        | Parameters  |
|------------------|-------------|
| Token embedding  | 38.6 M      |
| Positional emb.  | 0.8 M       |
| 12 × Transformer | 85.0 M      |
| LM head (tied)   | 0 (shared)  |
| **Total unique** | **~124 M**  |

---

## Extending the framework

Every component follows the same pattern: a small ABC defines the contract;
concrete classes implement it; `train.py` injects them by hand.

### Add a new loss function

```python
# loss/label_smoothed_ce.py
from loss.base import BaseLoss

class LabelSmoothedCrossEntropy(BaseLoss):
    def __init__(self, smoothing: float = 0.1) -> None:
        self.smoothing = smoothing

    def __call__(self, logits, targets):
        # ... your implementation
        pass
```

Then in `train.py`:
```python
loss_fn = LabelSmoothedCrossEntropy(smoothing=0.1)
```

### Add a new dataset

```python
# data/my_dataset.py
from data.base import BaseDataset

class MyDataset(BaseDataset):
    def __len__(self): ...
    def __getitem__(self, idx): ...
```

### Add a new logger (e.g. W&B)

```python
# loggers/wandb_logger.py
import wandb
from loggers.base import BaseLogger

class WandbLogger(BaseLogger):
    def log_start(self, n_params): wandb.init(...); wandb.log({"params": n_params})
    def log_step(self, step, loss, lr): wandb.log({"loss": loss, "lr": lr}, step=step)
    def log_checkpoint(self, path): ...
    def log_end(self, total_time): wandb.finish()
```

---

## Key design decisions

| Decision | Rationale |
|---|---|
| ABCs for every component | Enforces the contract; IDEs flag missing methods immediately |
| Loss computed outside the model | Model and objective stay decoupled; easy to swap loss |
| LR schedule implemented manually | No external scheduler dependency; full visibility in one function |
| Weight tying (token_emb ↔ lm_head) | ~38 M fewer parameters; standard in GPT-2 and beyond |
| Pre-LayerNorm blocks | More stable gradient flow than post-LN, especially early in training |
| `set_to_none=True` in zero_grad | Slightly faster than filling with zeros; frees memory earlier |
| Separate weight-decay param groups | Biases and LayerNorm params excluded from decay — standard GPT practice |
