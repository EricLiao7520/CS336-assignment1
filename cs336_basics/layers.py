import math
import torch
import torch.nn as nn
from einops import einsum, rearrange, reduce
class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device:torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        w = torch.empty((out_features, in_features), device=device, dtype=dtype)
        std = math.sqrt(2/(in_features + out_features))
        nn.init.trunc_normal_(w, mean=0.0, std=std, a=-3 * std, b = 3 * std)
        self.weight = nn.Parameter(w) #d_out d_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device: torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        w = torch.empty((num_embeddings, embedding_dim),device=device, dtype=dtype)
        std = 1
        nn.init.trunc_normal_(w, mean=0.0, std=std, a=-3 * std, b = 3 * std)
        self.weight = nn.Parameter(w) #num_embedding, embedding_dim

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        w = torch.ones(d_model, device=device, dtype=dtype)
        self.eps = eps
        self.d_model = d_model
        self.weight = nn.Parameter(w)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mean_sqrt = reduce(x.pow(2), "... d_model -> ... 1", "mean")
        rms = torch.sqrt(mean_sqrt + self.eps)
        result = (x / rms) * self.weight
        return result.to(in_dtype)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff, device: torch.device | None = None, dtype:torch.dtype | None = None):
        super().__init__()
        if d_ff is None:
            d_ff = max(64, round(((8 / 3) * d_model) / 64) * 64)
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        position = torch.arange(max_seq_len, device=device)
        freq = torch.arange(0, d_k, 2, device=device) / d_k
        inv_freq = 1.0 / (theta ** freq)
        angle = einsum(position, inv_freq, "i,k -> i k")
        self.register_buffer("cos", torch.cos(angle), persistent=False)
        self.register_buffer("sin", torch.sin(angle), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x_pairs = rearrange(x, "... seq (d_half two) -> ... seq d_half two", two=2)
        x_even = x_pairs[...,0]
        x_odd = x_pairs[...,1]
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        x_even_rot = x_even * cos - x_odd * sin
        x_odd_rot = x_even * sin + x_odd * cos
        x_before_merge = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        result = rearrange(x_before_merge, "... d_half two -> ... (d_half two)")
        return result


