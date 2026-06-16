import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CausalSelfAttention(nn.Module):

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float) -> None:
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"

        self.n_head  = n_head
        self.n_embd  = n_embd
        self.dropout = dropout

        # fused Q, K, V projection (3x n_embd output) — one matmul instead of three
        self.c_attn   = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj   = nn.Linear(n_embd, n_embd,     bias=False)
        # regularization
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # causal mask: lower-triangular matrix of 1s
        # shape: (1, 1, block_size, block_size) for easy broadcasting
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("bias", mask.view(1, 1, block_size, block_size))

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape   # batch, sequence length, embedding dim
        head_dim = C // self.n_head

        # project and split into Q, K, V 
        q, k, v = self.c_attn(x).split(C, dim=2)    # each: (B, T, C)

        # reshape to (B, n_head, T, head_dim) for batched attention
        def split_heads(t: Tensor) -> Tensor:
            return t.view(B, T, self.n_head, head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # scaled dot-product attention with causal mask
        scale = 1.0 / math.sqrt(head_dim)
        att = (q @ k.transpose(-2, -1)) * scale            # (B, nh, T, T)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        # weighted sum of values, merge heads 
        y = att @ v                                         # (B, nh, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # (B, T, C)

        return self.resid_drop(self.c_proj(y))
