"""Small dataset helpers for FER2013 and per-video temporal feature records."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class FER2013(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)
        if not {"pixels", "emotion"}.issubset(self.data.columns):
            raise ValueError("FER2013 CSV requires pixels and emotion columns")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        row = self.data.iloc[i]
        image = np.fromstring(row.pixels, sep=" ", dtype=np.float32)
        if image.size != 2304:
            raise ValueError("Invalid FER2013 image row")
        image = np.repeat(image.reshape(48, 48, 1) / 255.0, 3, axis=2)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), int(row.emotion)


class VideoWindows(Dataset):
    """Sliding windows stay within each video and retain low-quality frames."""
    def __init__(self, directory, length):
        self.items, self.length = [], length
        files = sorted(Path(directory).glob("*.npz"))
        if not files:
            raise FileNotFoundError("No extracted .npz files found: " + str(directory))
        for path in files:
            with np.load(path) as data:
                n = len(data["quality"])
            self.items += [(path, start) for start in range(max(0, n - length + 1))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, start = self.items[i]
        with np.load(path) as data:
            e = data["embeddings"][start:start + self.length].astype(np.float32)
            q = data["quality"][start:start + self.length].astype(np.float32)
        if len(e) != self.length:
            raise ValueError("Malformed feature sequence: " + str(path))
        return torch.from_numpy(e * q[:, None])
