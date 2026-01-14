# models/classifier.py

from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class PhotoQualityDataset(Dataset):
    """
    Dataset zakłada strukturę:
    data/train/
        blur/
        combo/
        jpeg/
        mblur/
        noise/
        ok/
        overexposed/
        pixel/
        underexposed/
    Każdy podfolder = jedna klasa.
    """

    def __init__(self, root_dir, img_size=224):
        self.root_dir = Path(root_dir)

        # klasy = nazwy podfolderów
        self.class_names = sorted(
            [d.name for d in self.root_dir.iterdir() if d.is_dir()]
        )
        self.class_to_idx = {cls: i for i, cls in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)

        # wczytujemy listę (ścieżka, label)
        self.samples = []
        for cls in self.class_names:
            cls_dir = self.root_dir / cls
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for img_path in cls_dir.glob(ext):
                    self.samples.append((img_path, self.class_to_idx[cls]))

        if len(self.samples) == 0:
            print(f"[PhotoQualityDataset] UWAGA: nie znaleziono żadnych obrazów w {root_dir}")

        # transformacje jak do ResNet-a
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)
