import torch
import torch.nn as nn

from .Modules import NormLayer, FFN
from .PositionalEncoder import PositionalEncoder
from .MultiHeadAttention import MultiHeadAttention


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, d_ff, dropout, max_seq_len):
        super().__init__()
        self.N = N
        self.embed = nn.Embedding(vocab_size, d_model)
        self.PE = PositionalEncoder(max_seq_len, d_model)

        self.layers = nn.ModuleList(
            [
                EncoderLayer(d_model, heads, d_ff, dropout) 
                for _ in range(N)
            ]
        )

        self.norm = NormLayer(d_model)

    def forward(self, src, mask):
        x = self.embed(src) # [B, T] -> [B, T, d_model]
        x = self.PE(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.1):
        super().__init__()
        self.ff = FFN(d_model, d_ff)
        self.norm1 = NormLayer(d_model)
        self.norm2 = NormLayer(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.attn = MultiHeadAttention(heads, d_model)

    def forward(self, x, mask):
        copy_x = self.norm1(x)
        x = x + self.dropout1(self.attn(copy_x, copy_x, copy_x, mask))
        copy_x = self.norm2(x)
        x = x + self.dropout2(self.ff(copy_x))
        return x

