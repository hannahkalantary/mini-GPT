"""
Single source of truth for model and training hyperparameters.
Change values here; nothing else in the codebase needs to be touched.
"""
from dataclasses import dataclass


@dataclass
class DataConfig:
    dataset_path:  str = "Salesforce/wikitext"
    dataset_name:  str = "wikitext-103-raw-v1"
    dataset_split: str = "train"
    text_field:    str = "text"


@dataclass
class ModelConfig:
    # ~124M params with these defaults (same as GPT-2 small)
    vocab_size: int  = 50_257
    block_size: int  = 1_024
    n_layer:    int  = 12
    n_head:     int  = 12
    n_embd:     int  = 768
    dropout:  float  = 0.1


@dataclass
class TrainConfig:
    # data
    seq_len:    int = 256
    batch_size: int = 16

    # optimiser
    max_steps:      int   = 1_000
    learning_rate: float  = 3e-4
    weight_decay:  float  = 0.1
    grad_clip:     float  = 1.0

    # gradient accumulation
    grad_accum_steps: int = 4       # effective batch = batch_size × grad_accum_steps

    # lr schedule (cosine with warmup)
    warmup_steps:   int   = 100     # steps to linearly ramp up lr
    lr_decay_steps: int   = 1_000  # should equal max_steps
    min_lr:        float  = 3e-5    # floor lr (usually learning_rate / 10)

    # eval
    eval_interval: int = 100
    eval_iters:    int = 20

    # logging / checkpointing
    log_interval:  int = 10
    ckpt_interval: int = 1_000
    ckpt_dir:      str = "checkpoints"

    # device
    device: str = "cuda"