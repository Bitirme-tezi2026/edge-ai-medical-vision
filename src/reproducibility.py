"""Tekrarlanabilirlik yardımcıları: Python/NumPy/PyTorch tohumlarını sabitler."""
import os
import random

import numpy as np

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = False) -> int:
    """random, numpy ve torch (CPU + CUDA) tohumlarını ayarlar.

    deterministic=True cuDNN'i deterministik moda alır (daha yavaş olabilir). Seçilen tohum döndürülür,
    böylece eğitim/budama günlüklerine yazılabilir.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader işçileri için tohum (torch.utils.data.DataLoader(worker_init_fn=seed_worker))."""
    import torch
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
