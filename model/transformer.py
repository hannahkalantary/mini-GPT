"""
Architecture:
    input_ids (B, T)
        ↓  token embedding + positional embedding
        ↓  dropout
        ↓  Block × n_layer   (attention + MLP, each with pre-LN and residual)
        ↓  final LayerNorm
        ↓  linear head → logits (B, T, vocab_size)

"""
import torch
import torch.nn as nn
from torch import Tensor

from config import ModelConfig
from model.blocks import Block


class TransformerLM(nn.Module):

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(cfg.vocab_size, cfg.n_embd),          # token embeddings
            wpe  = nn.Embedding(cfg.block_size, cfg.n_embd),          # position embeddings
            drop = nn.Dropout(cfg.dropout),
            h    = nn.ModuleList(                                       # transformer blocks
                [Block(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout)
                 for _ in range(cfg.n_layer)]
            ),
            ln_f = nn.LayerNorm(cfg.n_embd),                           # final layer norm
        ))

        # LM head: projects hidden states → logits over vocabulary
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: share token embedding and LM head weights
        self.transformer.wte.weight = self.lm_head.weight

        # Initialise weights (GPT-2 style: N(0, 0.02))
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        """
        Args:
            idx: (B, T) token ids, T ≤ block_size

        Returns:
            logits: (B, T, vocab_size)
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, (
            f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
        )
        device = idx.device

        # token + position embeddings
        pos = torch.arange(T, device=device)                  # (T,)
        x   = self.transformer.drop(
            self.transformer.wte(idx) + self.transformer.wpe(pos)
        )

        # transformer blocks
        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        return self.lm_head(x)   # (B, T, vocab_size)

    def num_params(self) -> int:
        """Unique trainable parameters (shared weights counted once)."""
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total
