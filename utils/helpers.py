# utils.py
import os
import yaml
import torch
import random
import logging
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf
from typing import Optional

logger = logging.getLogger(__name__)


def load_cfg(cfg_path: str):
    """加载配置文件"""
    with open(cfg_path, "r") as f:
        raw_cfg = yaml.load(f, Loader=yaml.FullLoader)
    logger.info(f'Loaded Config from {cfg_path}.')
    return OmegaConf.create(raw_cfg)

def save_cfg(cfg: OmegaConf, cfg_path: str):
    """保存配置文件"""
    with open(cfg_path, "w") as f:
        yaml.dump(OmegaConf.to_container(cfg), f, default_flow_style=False)
    logger.info(f'Saved Config to {cfg_path}.')



def set_seed(seed: int = 42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def setup_logging(log_dir):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format=('[%(asctime)s|%(name)s]- %(message)s'),
        datefmt='%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_dir / "output.log"),
            logging.StreamHandler()
        ]
    )

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str
):
    """保存检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None
):
    """加载检查点"""
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['loss']
