# ae_modules.py
import torch
import torch.nn as nn
from typing import List

class Encoder(nn.Module):
    """编码器模块"""
    
    def __init__(self, dim_list: List[int]):
        super().__init__()
        
        layers = nn.ModuleList()
        
        for i in range(len(dim_list) - 1):
            is_last = (i == len(dim_list) - 2)
            layer = self._build_layer(dim_list[i], dim_list[i + 1], is_last)
            layers.append(layer)
        
        self.layers = layers
    
    def _build_layer(self, dim_in: int, dim_out: int, is_last: bool) -> nn.Module:
        """构建单层"""
        if is_last:
            # [VAE修改]: 最后一层只保留 Linear，移除 LayerNorm
            # 我们需要原始值来计算 Mean 和 LogVar
            return nn.Linear(dim_in, dim_out)
        else:
            # 中间层：Linear + LayerNorm + ReLU
            return nn.Sequential(
                nn.Linear(dim_in, dim_out),
                nn.LayerNorm(dim_out),
                nn.ReLU()
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Decoder(nn.Module):
    """解码器模块"""
    
    def __init__(self, dim_list: List[int]):
        super().__init__()
        
        layers = nn.ModuleList()
        
        for i in range(len(dim_list) - 1):
            is_last = (i == len(dim_list) - 2)
            layer = self._build_layer(dim_list[i], dim_list[i + 1], is_last)
            layers.append(layer)
        
        self.layers = layers
    
    def _build_layer(self, dim_in: int, dim_out: int, is_last: bool) -> nn.Module:
        if is_last:
            return nn.Linear(dim_in, dim_out)
        else:
            return nn.Sequential(
                nn.Linear(dim_in, dim_out),
                nn.LayerNorm(dim_out),
                nn.ReLU()
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x