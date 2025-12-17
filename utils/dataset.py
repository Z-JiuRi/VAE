# dataset.py
import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, List


class ParamsDataset(Dataset):
    """
    每一条数据是 linear1 或 linear2 的某一行 (2048维向量)
    """
    
    def __init__(self, data_dir: str):
        self.samples: List[torch.Tensor] = []
        self._load_dir(data_dir)
            
    def _load_dir(self, root: str):
        """加载指定目录下的所有pth文件"""
        pth_files = sorted(glob.glob(os.path.join(root, "*.pth")))
        
        for pth_path in pth_files:
            W = torch.load(pth_path, weights_only=False)  # shape: [64, 2048]
            n_rows = W.shape[0]
            
            for row in range(n_rows):
                row_vec = W[row]
                self.samples.append(row_vec)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        row_vec = self.samples[idx]
        return row_vec.float()


def create_dataloader(cfg):
    """创建数据加载器，按 8:1:1 分割为 train/val/test"""
    dataset = ParamsDataset(data_dir=cfg.data.data_dir)

    total_size = len(dataset)
    train_size = int(total_size * 0.8)
    val_size = int(total_size * 0.1)
    test_size = total_size - train_size - val_size  # 保证总数对齐

    # 固定随机种子（如果 cfg 里有 seed 的话）
    generator = torch.Generator().manual_seed(getattr(cfg.data, "seed", 42))

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
