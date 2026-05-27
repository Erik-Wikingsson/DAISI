import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import data.SQG.constants as SQGConstants
from env_config import get_env


def _load_npy_data(data_path, nx=64, h=3):
    """Load SQG data from either a directory of .npy files or a single file."""
    if os.path.isdir(data_path):
        data_path = os.path.join(data_path, f"{nx}_{h}h")
        file_list = sorted(glob.glob(os.path.join(data_path, f"sqg_N{nx}_{h}hrly_*.npy")))

        if not file_list:
            raise ValueError(f"No .npy files found in directory {data_path} matching pattern sqg_N{nx}_{h}hrly_*.npy")

        data_list = [np.load(file_path) for file_path in file_list]
        return torch.tensor(np.concatenate(data_list, axis=0), dtype=torch.float32)

    if os.path.isfile(data_path):
        return np.load(data_path)

    if not data_path.endswith(".npy") and os.path.isfile(f"{data_path}.npy"):
        return np.load(f"{data_path}.npy")

    raise ValueError(f"Data path '{data_path}' does not exist as a file or directory")


class SQGDataset(Dataset):
    def __init__(self, data_path, nx=64, h=3, standardize=False):
        """
        Args:
            root_folder or data_path (str): Path to folder containing files or path to a single .npy file.
            nx (int): Spatial dimension of the data (default: 64).
            h (int): Forecast lead time in hours (default: 3).
            standardize (bool): Whether to standardize the data using mean and std from constants (default: False).
        """
        self.mean = SQGConstants.data_mean if standardize else 0.0
        self.std = SQGConstants.data_std if standardize else 1.0

        self.data = _load_npy_data(data_path, nx=nx, h=h)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        x = (x - self.mean) / self.std
        return x
