from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def numpy_loader(X: np.ndarray, y: np.ndarray, batch_size: int, *, shuffle: bool, pin_memory: bool) -> DataLoader:
    """将训练 numpy 面板转为 DataLoader（CPU Tensor；CUDA 时 pin_memory 加速拷贝）。"""
    xt = torch.from_numpy(np.ascontiguousarray(X)).float()
    yt = torch.from_numpy(np.ascontiguousarray(y)).float()
    ds = TensorDataset(xt, yt)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        pin_memory=pin_memory and torch.cuda.is_available(),
        num_workers=0,
    )
