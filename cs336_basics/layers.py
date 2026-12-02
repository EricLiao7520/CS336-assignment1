import math
import torch
import torch.nn as nn
from einops import einsum, rearrange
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
