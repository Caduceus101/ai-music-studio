# dataset.py
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BinaryMidiDataset(Dataset):
    def __init__(self, bin_path: str, seq_len: int = 1024):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode='r')
        self.seq_len = seq_len
        self.length = len(self.data) - seq_len - 1

    def __len__(self):
        return self.length // self.seq_len

    def __getitem__(self, idx):
        start = random.randint(0, self.length)
        chunk = self.data[start: start + self.seq_len + 1]

        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def make_loader_bin(bin_path: str, batch_size: int, seq_len: int):
    ds = BinaryMidiDataset(bin_path, seq_len=seq_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)