import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    """
    Implement Feed-Forward Network for transformer model.
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)  # d_model -> d_ff
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)  # d_ff -> d_model

    def forward(self, x):
        x = self.fc2(self.dropout(F.relu(self.fc1(x))))
        return x


class NormLayer(nn.Module):
    """
    Normalize the input tensor, make each element have same mean and variance.
    """
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.size = d_model

        # Parameters of the normalization layer
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.beta = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        numerator = x - x.mean(dim=-1, keepdim=True)
        denominator = x.std(dim=-1, keepdim=True) + self.eps
        norm = self.alpha * (numerator / denominator) + self.beta
        return norm