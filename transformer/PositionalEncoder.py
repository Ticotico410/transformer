import torch
import torch.nn as nn
import math


class PositionalEncoder(nn.Module):
    """
    Define positional encoding for transformer model.
    PE(pos, 2i) = sin(pos / (10000^(2i/d_model)))
    PE(pos, 2i+1) = cos(pos / (10000^(2i/d_model)))
    """
    def __init__(self, max_seq_len, d_model):
        super().__init__()
        self.d_model = d_model  # feature dimension
        
        # Create a constant PE matrix
        PE = torch.zeros(max_seq_len, d_model)
        for pos in range(max_seq_len):
            for i in range(0, d_model, 2):
                PE[pos, i] = math.sin(pos / (10000 ** (2 * i / d_model)))
                PE[pos, i + 1] = math.cos(pos / (10000 ** (2 * (i + 1) / d_model)))
        PE = PE.unsqueeze(0)  # [max_seq_len, d_model] -> [1, max_seq_len, d_model]

        # Register PE as a buffer for avoiding being updated by optimizer
        self.register_buffer('PE', PE)

    def forward(self, x):
        # Scale input embedding x for avoiding the value be masked out by PE
        x = x * math.sqrt(self.d_model)
        seq_len = x.size(1)
        # Add PE to the input embedding x
        x = x + self.PE[:, : seq_len, :]
        return x

