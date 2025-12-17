import torch
import torch.nn as nn
from typing import Tuple

from models.ae_modules import Encoder, Decoder


class VariationalAutoEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        # VAE 通常不需要显式的 input noise，但如果配置里有可以保留
        self.input_noise_factor = float(cfg.model.input_noise_factor)
        
        self.encoder = Encoder(cfg.model.enc_dim_list)
        self.decoder = Decoder(cfg.model.dec_dim_list)
        
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from N(0,1).
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # 推理阶段直接返回均值 (deterministic)
            return mu

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回 mu 和 logvar
        """
        result = self.encoder(x)
        # 将输出切分为 mu 和 logvar (假设 enc_dim_list 最后一维是 latent_dim * 2)
        mu, logvar = torch.chunk(result, 2, dim=-1)
        return mu, logvar
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
    
    def forward(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        if self.training and self.input_noise_factor > 0:
            x = self._add_noise(x, self.input_noise_factor)
        
        # 1. Encode
        mu, logvar = self.encode(x)
        
        # 2. Reparameterize
        z = self.reparameterize(mu, logvar)
        
        # 3. Decode
        reconstructed = self.decode(z)
        
        # 返回 重建值, 输入值(用于loss), 均值, 对数方差
        return reconstructed, x, mu, logvar
    
    def _add_noise(self, x: torch.Tensor, noise_factor: float) -> torch.Tensor:
        noise = torch.randn_like(x) * noise_factor
        return x + noise
    
    def _z_score(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + 1e-8
        return (x - mean) / std
    
    def get_latent(
        self, 
        x: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.encode(x)
    
    def get_reconstruct(
        self, 
        x: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            reconstructed, _ = self.forward(x)
            return reconstructed
