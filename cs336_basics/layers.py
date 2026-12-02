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

        