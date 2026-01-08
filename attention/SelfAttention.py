import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelfAttention(nn.Module):
    def __init__(self, dim_model, dim_k, dim_v, bias=False):
        super(SelfAttention, self).__init__()
        self.dim_model = dim_model  # feature dimension
        self.dim_k = dim_k          # key dimension: dim_k = dim_model / num_heads
        self.dim_v = dim_v          # value dimension: dim_v = dim_model / num_heads

        # Define linear layers for queries, keys, and values
        self.linear_q = nn.Linear(dim_model, dim_k, bias=bias)
        self.linear_k = nn.Linear(dim_model, dim_k, bias=bias)
        self.linear_v = nn.Linear(dim_model, dim_v, bias=bias)
        self.scale = 1 / math.sqrt(dim_k)

    def forward(self, x, mask=None):
        """Computes self-attention output for a given input tensor x"""
        B, T, D = x.shape
        assert D == self.dim_model, "Wrong feature dimension"

        q = self.linear_q(x)  # (B, T, dim_k)
        k = self.linear_k(x)  # (B, T, dim_k)
        v = self.linear_v(x)  # (B, T, dim_v)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)  # (B, T, T)
        output = torch.matmul(attn, v)    # (B, T, dim_v)
        return output, attn
        
    
if __name__ == "__main__":
    dim_model = 4
    dim_k = 3
    dim_v = 3

    # TODO: Check the dimension of the input tensor
    """
    x.shape: (B, T, D)
    B: batch size
    T: sequence length (number of tokens)
    D: feature dimension (dim_model)
    """
    x = torch.tensor([[[1, 0, 1, 0], [0, 2, 0, 2], [1, 1, 1, 1]]], dtype=torch.float32)
    print("Input shape: ", x.shape)  # (B=1, T=3, D=4)
    

    # Compute self-attention function
    self_attn = SelfAttention(dim_model, dim_k, dim_v)


    # TODO: Check the dimension of W_Q, W_K, W_V
    """
    W_Q.shape: (dim_model, dim_k)
    W_K.shape: (dim_model, dim_k)
    W_V.shape: (dim_model, dim_v)
    Note: In PyTorch, the weight matrix of a Linear layer is stored in the format (out_features, in_features).
    So, we need to transpose the weight matrix to get the correct shape.
    """
    W_Q = self_attn.linear_q.weight.T  # (dim_model=4, dim_k=3)
    W_K = self_attn.linear_k.weight.T  # (dim_model=4, dim_k=3)
    W_V = self_attn.linear_v.weight.T  # (dim_model=4, dim_v=3)
    print("W_Q.shape: ", W_Q.shape, "W_K.shape: ", W_K.shape, "W_V.shape: ", W_V.shape)


    # TODO: Check the dimension of Queries, Keys, and Values
    """
    Q.shape: (B, T, dim_k)
    K.shape: (B, T, dim_k)
    V.shape: (B, T, dim_v)
    """
    Q = self_attn.linear_q(x)  # (B=1, T=3, dim_k=3)
    K = self_attn.linear_k(x)  # (B=1, T=3, dim_k=3)
    V = self_attn.linear_v(x)  # (B=1, T=3, dim_v=3)
    print("Q.shape: ", Q.shape, "K.shape: ", K.shape, "V.shape: ", V.shape)


    # TODO: Check the dimension of attention
    output, attn = self_attn(x)

    attn_1 = attn[:, 0, :]
    attn_2 = attn[:, 1, :]
    attn_3 = attn[:, 2, :]
    print("Attention of token 1 to all tokens: ", attn_1)
    print("Attention of token 2 to all tokens: ", attn_2)
    print("Attention of token 3 to all tokens: ", attn_3)


    # TODO: Check the dimension of attention and output
    print("Attention shape: ", attn.shape)  # (B=1, T=3, T=3)
    print("Output shape: ", output.shape)   # (B=1, T=3, dim_v=3)
    print("Output: ", output)
