import numpy as np 
import polars as pl
from torch.utils.data.dataset import Dataset
import torch 
from utility import astro_utility as au


class AstroDataset(Dataset):

    def __init__(self, X_data, y_data, X_errors=None):
        self.X_data = self._to_float_tensor(X_data)
        self.y_data = self._to_long_tensor(y_data)
        self.X_errors = None if X_errors is None else self._to_float_tensor(X_errors)

        if len(self.X_data) != len(self.y_data):
            raise ValueError(
                f"X_data and y_data have different lengths: "
                f"{len(self.X_data)} vs {len(self.y_data)}"
            )

        if self.X_errors is not None and len(self.X_errors) != len(self.X_data):
            raise ValueError(
                f"X_errors and X_data have different lengths: "
                f"{len(self.X_errors)} vs {len(self.X_data)}"
            )

    def _to_float_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.float()

        if isinstance(x, np.ndarray):
            return torch.tensor(x, dtype=torch.float32)

        if isinstance(x, pl.DataFrame):
            return torch.tensor(x.to_numpy(), dtype=torch.float32)

        raise TypeError(f"Unsupported input type: {type(x)}")

    def _to_long_tensor(self, y):
        if isinstance(y, torch.Tensor):
            return y.long().squeeze()

        if isinstance(y, np.ndarray):
            return torch.tensor(y, dtype=torch.long).squeeze()

        if isinstance(y, pl.DataFrame):
            return torch.tensor(y.to_numpy(), dtype=torch.long).squeeze()

        if isinstance(y, pl.Series):
            return torch.tensor(y.to_numpy(), dtype=torch.long)

        raise TypeError(f"Unsupported target type: {type(y)}")
    
    def get_min_values(self):
        return self.X_data.min(dim=0).values
    
    def get_max_values(self):
        return self.X_data.max(dim=0).values
        
    def __len__(self):
        return len(self.X_data)

    def __getitem__(self, idx):
        if self.X_errors is None:
            return self.X_data[idx], self.y_data[idx]
        return self.X_data[idx], self.y_data[idx], self.X_errors[idx]