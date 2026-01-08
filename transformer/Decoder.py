import torch
import torch.nn as nn

from .Modules import NormLayer, FFN
from .PositionalEncoder import PositionalEncoder
from .MultiHeadAttention import MultiHeadAttention


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, d_ff, dropout, max_seq_len):
        super().__init__()
        self.N = N
        self.embed = nn.Embedding(vocab_size, d_model)
        self.PE = PositionalEncoder(max_seq_len, d_model)
        
        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, heads, d_ff, dropout) 
                for _ in range(N)
            ]
        )
        self.norm = NormLayer(d_model)

    def forward(self, trg, encoder_outputs, src_mask, trg_mask):
        x = self.embed(trg) # [B, T] -> [B, T, d_model]
        x = self.PE(x)
        for layer in self.layers:
            x = layer(x, encoder_outputs, src_mask, trg_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout=0.1):
        super().__init__()
        self.ff = FFN(d_model, d_ff)
        self.norm1 = NormLayer(d_model)
        self.norm2 = NormLayer(d_model)
        self.norm3 = NormLayer(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.attn1 = MultiHeadAttention(heads, d_model)  # self-attention
        self.attn2 = MultiHeadAttention(heads, d_model)  # cross-attention

    def forward(self, x, encoder_outputs, src_mask, trg_mask):
        copy_x = self.norm1(x)
        x = x + self.dropout1(self.attn1(copy_x, copy_x, copy_x, trg_mask))
        copy_x = self.norm2(x)
        x = x + self.dropout2(self.attn2(copy_x, encoder_outputs, encoder_outputs, src_mask))
        copy_x = self.norm3(x)
        x = x + self.dropout3(self.ff(copy_x))
        return x

