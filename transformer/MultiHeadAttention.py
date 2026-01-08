import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    Implement multi-head attention for transformer model.
    """
    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // heads
        self.heads = heads

        assert(self.d_k * heads == d_model), "Embedding size needs to be divisible by heads"

        # Define linear layers for queries, keys, and values
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        # q: [B, Tq, d_model]
        # k,v: [B, Tk, d_model]
        B, Tq, _ = q.shape
        _, Tk, _ = k.shape
        # Linear transformation for queries, keys, and values
        # [B, T?, d_model] -> [B, heads, T?, d_k]
        q = self.q_linear(q).view(B, Tq, self.heads, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(B, Tk, self.heads, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(B, Tk, self.heads, self.d_k).transpose(1, 2)  

        # Compute attention 
        # [B, heads, Tq, d_k] -> [B, heads, Tq, d_k]
        output = self.attention(q, k, v, self.d_k, mask, self.dropout)
        # [B, heads, Tq, d_k] -> [B, Tq, heads, d_k] -> [B, Tq, d_model]
        concat = output.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        # [B, Tq, d_model] -> [B, Tq, d_model]
        output = self.out(concat)
        return output

    def attention(self, q, k, v, d_k, mask=None, dropout=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # [B, heads, Tq, Tk]
        if mask is not None:
            # mask 可能是 [B, 1, 1, T] 或 [B, 1, T, T]
            # scores 是 [B, heads, Tq, Tk]
            # 需要确保 mask 能正确广播到 scores 的形状
            if mask.dim() == 4:
                if mask.shape[1] == 1 and mask.shape[2] == 1:
                    # [B, 1, 1, T] -> 直接广播到 [B, heads, T, T]
                    pass
                elif mask.shape[1] == 1:
                    # [B, 1, T, T] -> 直接广播到 [B, heads, T, T]
                    pass
            elif mask.dim() == 3:
                # [B, T, T] -> [B, 1, T, T]
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)
        scores = F.softmax(scores, dim=-1)
        
        if dropout is not None:
            scores = dropout(scores)
        output = torch.matmul(scores, v)
        return output
