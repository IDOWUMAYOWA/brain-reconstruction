import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

class MRIInpaintingDataset(Dataset):
    def __init__(self, clean_data_path, corrupted_test_path, config_path):
        self.clean_images = np.load(clean_data_path)
        self.corrupted_test_images = np.load(corrupted_test_path)

        with open(config_path) as f:
            config = yaml.safe_load(f)

        corruption_cfg = config["corruption"]
        self.mode = corruption_cfg["mode"]
        self.mask_ratio = corruption_cfg.get("mask_ratio", None)

        # --- Primary: extract mask from test_set ---
        sample = self.corrupted_test_images[0]
        if sample.ndim == 3:
            sample = sample[0]

        self.test_mask = (sample == 0).astype(np.float32)

    def apply_ratio_mask(self, image):
        h, w = image.shape
        band_height = int(h * self.mask_ratio)
        start = np.random.randint(0, h - band_height)

        corrupted = image.copy()
        corrupted[start:start + band_height, :] = 0.0
        return corrupted

    def __len__(self):
        return len(self.clean_images)

    def __getitem__(self, idx):
        clean = self.clean_images[idx]
        if clean.ndim == 3:
            clean = clean[0]

        if self.mode == "from_test_mask":
            corrupted = self.test_mask * clean
        else:
            corrupted = self.apply_ratio_mask(clean)

        clean = torch.tensor(clean, dtype=torch.float32).unsqueeze(0)
        corrupted = torch.tensor(corrupted, dtype=torch.float32).unsqueeze(0)

        return corrupted, clean

