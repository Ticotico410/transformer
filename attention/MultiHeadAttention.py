import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    实现方式：合并投影（Concatenated Projections）
    - 先通过 W_Q, W_K, W_V 投影到 d_model 维度
    - 再 reshape 分割成 num_heads 个头
    """
    
    def __init__(self, d_model, num_heads, dropout=0.0):
        """
        Args:
            d_model: 模型维度（特征维度）
            num_heads: 注意力头数
            dropout: Dropout 概率（默认0.0，即不使用）
        """
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0, f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 合并投影：W_Q, W_K, W_V 都是 (d_model, d_model)
        # 输出 (B, T, d_model)，然后 reshape 分割成多个头
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        
        # 输出投影：W_O (d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Multi-Head Attention 前向传播
        
        Args:
            x: 输入张量 (B, T, d_model)
            mask: 掩码张量 (B, T) 或 (B, T, T)，mask==0 的位置会被掩码
        
        Returns:
            out: 输出张量 (B, T, d_model)
            attn: 注意力权重矩阵 (B, H, T, T)，每个头一个注意力矩阵
        """
        B, T, d_model = x.shape
        assert d_model == self.d_model, f"输入维度 {d_model} 与模型维度 {self.d_model} 不匹配"
        
        # ========== 步骤1: 线性投影得到 Q, K, V ==========
        # 输入: x (B, T, d_model)
        # 输出: Q, K, V 都是 (B, T, d_model)
        Q = self.W_Q(x)  # (B, T, d_model)
        K = self.W_K(x)  # (B, T, d_model)
        V = self.W_V(x)  # (B, T, d_model)
        
        # ========== 步骤2: Reshape 分割成多个头 ==========
        # (B, T, d_model) -> (B, T, H, d_k)
        # 例如: (B, T, 512) -> (B, T, 8, 64) 如果 H=8, d_k=64
        Q = Q.view(B, T, self.num_heads, self.d_k)  # (B, T, H, d_k)
        K = K.view(B, T, self.num_heads, self.d_k)  # (B, T, H, d_k)
        V = V.view(B, T, self.num_heads, self.d_k)  # (B, T, H, d_k)
        
        # ========== 步骤3: 转置维度以便并行计算 ==========
        # (B, T, H, d_k) -> (B, H, T, d_k)
        # 这样每个头可以独立进行矩阵运算
        Q = Q.transpose(1, 2)  # (B, H, T, d_k)
        K = K.transpose(1, 2)  # (B, H, T, d_k)
        V = V.transpose(1, 2)  # (B, H, T, d_k)
        
        # ========== 步骤4: Scaled Dot-Product Attention ==========
        # 计算注意力分数: scores = Q @ K^T / sqrt(d_k)
        # Q: (B, H, T, d_k), K^T: (B, H, d_k, T)
        # scores: (B, H, T, d_k) @ (B, H, d_k, T) -> (B, H, T, T)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, H, T, T)
        
        # 应用 mask（如果有）
        if mask is not None:
            # mask 可能是 (B, T) 或 (B, T, T)
            if mask.dim() == 2:
                # (B, T) -> (B, 1, 1, T) 用于广播
                mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            elif mask.dim() == 3:
                # (B, T, T) -> (B, 1, T, T) 用于广播
                mask = mask.unsqueeze(1)  # (B, 1, T, T)
            # mask==0 的位置设为 -inf，mask==1 的位置保持不变
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax 归一化得到注意力权重
        # attn: (B, H, T, T)，每一行是一个概率分布（和为1）
        attn = F.softmax(scores, dim=-1)  # (B, H, T, T)
        
        # 应用 dropout
        attn = self.dropout(attn)
        
        # 加权聚合 Value: head_out = attn @ V
        # attn: (B, H, T, T), V: (B, H, T, d_k)
        # head_out: (B, H, T, T) @ (B, H, T, d_k) -> (B, H, T, d_k)
        head_out = torch.matmul(attn, V)  # (B, H, T, d_k)
        
        # ========== 步骤5: Concat 所有头 ==========
        # 转置: (B, H, T, d_k) -> (B, T, H, d_k)
        head_out = head_out.transpose(1, 2)  # (B, T, H, d_k)
        
        # Reshape: (B, T, H, d_k) -> (B, T, H*d_k) = (B, T, d_model)
        # 这里 concat 是沿着最后一维（d_k 维度），将 H 个 d_k 维向量拼接成 d_model 维
        out = head_out.contiguous().view(B, T, self.d_model)  # (B, T, d_model)
        
        # ========== 步骤6: 输出投影 ==========
        # 通过 W_O 投影: (B, T, d_model) -> (B, T, d_model)
        out = self.W_O(out)  # (B, T, d_model)
        
        # 返回 dropout 之前的注意力权重（softmax 后的，每行和为1）
        return out, attn


if __name__ == "__main__":
    """
    最小单元测试
    """
    print("="*70)
    print("Multi-Head Attention 单元测试")
    print("="*70)
    
    # 设置参数
    B = 1          # batch size
    T = 10         # number of tokens (sequence length)
    d_model = 512  # model dimension
    num_heads = 8  # number of heads
    d_k = d_model // num_heads  # dimension of each head
    
    print(f"\n【参数设置】")
    print(f"  Batch size: {B}")
    print(f"  Number of tokens: {T}")
    print(f"  Model dimension: {d_model}")
    print(f"  Number of heads: {num_heads}")
    print(f"  Dimension of each head: {d_k}")
    
    # 创建模型
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    
    # 创建随机输入
    x = torch.randn(B, T, d_model)
    print(f"\n【输入】")
    print(f"  x.shape: {x.shape} <==> (B={B}, T={T}, d_model={d_model})")
    
    # 前向传播
    out, attn = mha(x)
    
    print(f"\n【输出】")
    print(f"  out.shape: {out.shape} <==> (B={B}, T={T}, d_model={d_model})")
    print(f"  attn.shape: {attn.shape} <==> (B={B}, H={num_heads}, T={T}, T={T})")
    
    # 验证维度
    assert out.shape == (B, T, d_model), f"输出维度错误: {out.shape} != ({B}, {T}, {d_model})"
    assert attn.shape == (B, num_heads, T, T), f"注意力维度错误: {attn.shape} != ({B}, {num_heads}, {T}, {T})"
    
    # 验证注意力权重是概率分布（每行和为1）
    attn_sum = attn.sum(dim=-1)  # (B, H, T)
    assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5), \
        "注意力权重每行应该和为1（概率分布）"
    
    print(f"\n【验证通过】")
    print(f"  ✓ 输出维度正确")
    print(f"  ✓ 注意力权重维度正确")
    print(f"  ✓ 注意力权重是概率分布（每行和为1）")
    
    # 测试带 mask 的情况
    print(f"\n【测试 Mask】")
    mask = torch.ones(B, T)  # (B, T)
    mask[0, 5:] = 0  # 第一个样本的后5个位置被掩码
    print(f"  mask.shape: {mask.shape}")
    print(f"  mask[0]: {mask[0]}")
    
    out_masked, attn_masked = mha(x, mask=mask)
    print(f"  out_masked.shape: {out_masked.shape}")
    print(f"  attn_masked.shape: {attn_masked.shape}")
    
    # 检查被掩码位置的注意力权重是否为0
    # 第一个样本，所有头，第0个token对第5-9个token的注意力应该接近0
    masked_attn = attn_masked[0, :, 0, 5:].mean()  # 第一个样本，所有头，第0个token对掩码位置的平均注意力
    print(f"  被掩码位置的平均注意力权重: {masked_attn.item():.6f} (应该接近0)")
    
    print(f"\n" + "="*70)
    print("测试完成！")
    print("="*70)
