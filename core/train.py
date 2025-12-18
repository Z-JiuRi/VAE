# train.py
import os
import argparse
import logging
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from utils.helpers import load_cfg, save_cfg, set_seed, setup_logging, save_checkpoint
from utils.scheduler import get_lr_schedule
from utils.dataset import create_dataloader
from utils.visualize import setup_global_fonts, plot_value_hist, plot_heatmap
from models.autoencoder import VariationalAutoEncoder

logger = logging.getLogger(__name__)

def vae_loss_function(recon_x, x, mu, logvar, kl_weight):
    """
    VAE Loss = MSE + KL Divergence
    """
    # 1. Reconstruction Loss (MSE)
    mse_loss = nn.functional.mse_loss(recon_x, x)
    
    # 2. KL Divergence
    # KLD = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # 使用 mean reduction 以匹配 mse_loss 的量级，或者根据维度调整权重
    # 这里我们计算每个样本的 KLD 然后取平均
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kld_loss = torch.mean(kld_loss)

    total_loss = mse_loss + kl_weight * kld_loss
    return total_loss, mse_loss, kld_loss

def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    kl_weight: float,
    device: str,
    epoch: int,
    output_dir: str,
) -> float:
    """训练一个epoch"""
    model.train()
    
    total_loss = 0.0
    total_mse = 0.0
    total_kld = 0.0
    total_cos = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, data in enumerate(pbar):
        data = data.to(device)
        optimizer.zero_grad()
        
        # 前向传播 (reconstructed, input, mu, logvar)
        reconstructed, original, mu, logvar = model(data)
        
        # 计算损失
        loss, mse, kld = vae_loss_function(reconstructed, original, mu, logvar, kl_weight)
        
        # 指标监控
        cos = 1 - nn.functional.cosine_similarity(reconstructed, original, dim=1).mean()
        
        if (epoch == 1 or (epoch % 50 == 0)) and batch_idx == len(dataloader) - 1:
            plot_value_hist(reconstructed, original, f"{output_dir}/hists/Hist_{epoch}.png")
            plot_heatmap(reconstructed, original, f"{output_dir}/heatmaps/Heatmap_{epoch}.png")
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_mse += mse.item()
        total_kld += kld.item()
        total_cos += cos.item()
        
        pbar.set_postfix({
            'loss': f"{loss.item():.4e}",
            'mse': f"{mse.item():.4e}",
            'kld': f"{kld.item():.4e}",
            'lr': f"{optimizer.param_groups[0]['lr']:.4e}"
        })
        
    avg_loss = total_loss / len(dataloader)
    avg_mse = total_mse / len(dataloader)
    avg_kld = total_kld / len(dataloader)
    avg_cos = total_cos / len(dataloader)
    
    return avg_loss, avg_mse, avg_kld, avg_cos

def evaluate(
    model: nn.Module,
    dataloader,
    kl_weight: float,
    device: str
) -> float:
    """评估模型"""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_kld = 0.0
    
    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            reconstructed, original, mu, logvar = model(data)
            
            loss, mse, kld = vae_loss_function(reconstructed, original, mu, logvar, kl_weight)
            
            total_loss += loss.item()
            total_mse += mse.item()
            total_kld += kld.item()
    
    return total_loss / len(dataloader), total_mse / len(dataloader), total_kld / len(dataloader)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    set_seed(cfg.data.seed)
    
    exp_dir = Path("exps") / cfg.train.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ["logs", "checkpoints", "results/hists", "results/heatmaps"]:
        (exp_dir / subdir).mkdir(parents=True, exist_ok=True)
    
    save_cfg(cfg, str(exp_dir / "logs" / "config.yaml"))
    setup_logging(exp_dir / "logs")
    setup_global_fonts()
    
    device = f'cuda:{cfg.train.gpu}' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    train_dataloader, val_dataloader, test_dataloader = create_dataloader(cfg)
    
    model = VariationalAutoEncoder(cfg).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay)
    )
    
    # Scheduler Setup (Same as before)
    if cfg.train.scheduler == 'cosine_warmup':
        kwargs = {
            'scheduler_type': cfg.train.scheduler,
            'warmup_epochs': 0.1 * cfg.train.epochs,
            'max_epochs': cfg.train.epochs,
            'warmup_start_lr': 1.0e-8,
            'eta_min': 1.0e-8
        }
    else:
        kwargs = {
            'scheduler_type': cfg.train.scheduler,
            'T_max': cfg.train.epochs,
            'eta_min': 1.0e-8
        }
    scheduler = get_lr_schedule(optimizer, **kwargs)
    
    writer = SummaryWriter(log_dir=str(exp_dir / "logs"))
    target_kl_weight = float(getattr(cfg.model, 'kl_weight', 1e-4))
    warmup_epochs = int(cfg.train.epochs * 0.1)
    
    for epoch in range(1, cfg.train.epochs + 1):
        if epoch <= warmup_epochs:
            kl_weight = 0.0
        else:
            ratio = (epoch - warmup_epochs) / (cfg.train.epochs - warmup_epochs)
            kl_weight = target_kl_weight * ratio

        train_loss, train_mse, train_kld, train_cos = train_epoch(
            model, train_dataloader, optimizer, kl_weight, device, epoch, str(exp_dir / "results")
        )
        scheduler.step()
        
        logger.info(f"[T] Ep {epoch} KLW={kl_weight:.2e} Loss={train_loss:.4e} MSE={train_mse:.4e} KLD={train_kld:.4e} Cos={train_cos:.4e}")
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/mse", train_mse, epoch)
        writer.add_scalar("train/kld", train_kld, epoch)
        writer.add_scalar("train/kl_weight", kl_weight, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
        
        if epoch % cfg.train.eval_interval == 0:
            val_loss, val_mse, val_kld = evaluate(model, val_dataloader, kl_weight, device)
            logger.info(f"[V] Ep {epoch} Loss={val_loss:.4e} MSE={val_mse:.4e}")
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/mse", val_mse, epoch)

        if epoch % cfg.train.save_interval == 0:
            save_checkpoint(
                model, optimizer, epoch, train_loss,
                str(exp_dir / "checkpoints" / f'epoch_{epoch}.pt')
            )
    
    # 测试集评估
    test_loss, test_mse, test_kld = evaluate(model, test_dataloader, kl_weight, device)
    logger.info(f"[T] Test Loss={test_loss:.4e} MSE={test_mse:.4e} KLD={test_kld:.4e}")
    writer.add_scalar("test/loss", test_loss, epoch)
    writer.add_scalar("test/mse", test_mse, epoch)
    writer.add_scalar("test/kld", test_kld, epoch)
    
    writer.close()

if __name__ == '__main__':
    main()