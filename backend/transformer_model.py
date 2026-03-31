from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x):
        B, L, D = x.shape
        #  MPS İçin FlashAttention Optimizasyonu
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # RAM Şişmesini Engelleyen SDPA Komutu (is_causal=True ile geleceği maskeler)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        return self.proj(out)


class MusicTransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout):
        super().__init__()
        self.attn = SDPAAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class MusicTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=768, n_head=12, num_layers=12, dim_ff=3072, dropout=0.1, device="cpu",
                 max_ctx_len=1024):
        super().__init__()
        self.device = device
        self.max_ctx_len = max_ctx_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_ctx_len, d_model)  # Mutlak Pozisyonlama

        self.layers = nn.ModuleList(
            [MusicTransformerLayer(d_model, n_head, dim_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.to(device)

    def forward(self, x):
        B, L = x.shape
        positions = torch.arange(0, L, dtype=torch.long, device=self.device).unsqueeze(0)

        h = self.embed(x) + self.pos_embed(positions)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h)), None