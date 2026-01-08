import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAdd(nn.Module):
    """
    Show the Add & Norm operation in transformer decoder, cross-attention layer.
    """
    def __init__(self):
        super().__init__()
        # weight matrices for queries, keys, and values in multi-head attention module
        self.W_Q = nn.Linear(512, 512)
        self.W_K = nn.Linear(512, 512)
        self.W_V = nn.Linear(512, 512)

        # weight matrix for output projection
        self.W_O = nn.Linear(512, 512)

        # normalization layer
        self.norm = nn.LayerNorm(normalized_shape=512, elementwise_affine=True)

        # dropout layer
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, Q, K, V, mask=None):
        # b sentences, each sentence has 50 tokens, each token is encoded into 512-dimensional vector
        # Q, K, V = [b, 50, 512]
        b = Q.shape[0]

        # Clone Query for shortcut connection
        Q_clone = Q.clone()

        # Normalize Query, Key, Value
        Q = self.norm(Q)
        K = self.norm(K)
        V = self.norm(V)

        # Linear transformation for Query, Key, Value
        # [b, 50, 512] -> [b, 50, 512]
        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        # Slice Query, Key, Value into multiple heads
        # [b, 50, 512] -> [b, 8, 50, 64]
        Q = Q.view(b, 50, 8, 64).permute(0, 2, 1, 3)
        K = K.view(b, 50, 8, 64).permute(0, 2, 1, 3)
        V = V.view(b, 50, 8, 64).permute(0, 2, 1, 3)

        # Compute self-attention
        # [b, 8, 50, 64] -> [b, 8, 50, 64]
        attn_output = self.attention(Q, K, V, mask)

        # Concatenate all heads 
        # [b, 8, 50, 64] -> [b, 50, 8, 64] -> [b, 50, 512]
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(b, 50, 512)

        # Compute output
        # [b, 50, 512] -> [b, 50, 512]
        attn_output = self.dropout(self.W_O(attn_output))

        # Shortcut connection
        # [b, 50, 512] -> [b, 50, 512]
        output = Q_clone + attn_output
        return output

    def attention(self, Q, K, V, mask=None):
        # 1. Compute attention scores
        # [b, 8, 50, 64] -> [b, 8, 50, 50]
        score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(64) # d_model / num_heads
        # 2. Apply mask: mask out padded tokens
        if mask is not None:
            mask_ = mask[:, None, None, :]  # [b, 1, 1, 50]
            score = score.masked_fill(mask_ == 0, float('-inf'))
        # 3. Softmax to get attention weights
        # [b, 8, 50, 50] -> [b, 8, 50, 50]
        attn = F.softmax(score, dim=-1)
        # 4. Compute output
        # [b, 8, 50, 50] -> [b, 8, 50, 64]
        return torch.matmul(attn, V)


