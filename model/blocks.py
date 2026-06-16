"""

Design follows:
  - Pre-LayerNorm (applied before each sub-layer, not after)
  - Residual connections around attention and MLP
  - GELU activation in the MLP (same as GPT-2)

"""
import torch.nn as nn
from torch import Tensor

from model.attention import CausalSelfAttention


class MLP(nn.Module):

    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    """Single transformer block: pre-LN → attention → residual → pre-LN → MLP → residual.

    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp  = MLP(n_embd, dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))   # attention sub-layer with residual
        x = x + self.mlp(self.ln_2(x))    # MLP sub-layer with residual
        return x
