"""
config.py

Single source of truth for model and training hyperparameters.
Change values here; nothing else in the codebase needs to be touched.
"""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    # ~124M params with these defaults (same as GPT-2 small)
    vocab_size: int  = 50_257
    block_size: int  = 1_024   # max sequence length
    n_layer: int     = 12
    n_head: int      = 12
    n_embd: int      = 768
    dropout: float   = 0.1


@dataclass
class TrainConfig:
    # data
    seq_len: int        = 256      # context length during training
    batch_size: int     = 16

    # optimiser
    max_steps: int      = 10_000
    learning_rate: float = 3e-4
    weight_decay: float  = 0.1
    grad_clip: float     = 1.0

    # logging / checkpointing
    log_interval: int   = 10
    ckpt_interval: int  = 100
    ckpt_dir: str       = "checkpoints"

    # device
    device: str         = "cuda"   # falls back to cpu automatically
