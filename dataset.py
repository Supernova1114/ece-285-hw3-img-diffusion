import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

Image.MAX_IMAGE_PIXELS = None


def find_images(root):
    paths = []
    for folder, _, files in os.walk(root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
                paths.append(os.path.join(folder, f))
    paths.sort()
    return paths


class HistopathologyDataset(Dataset):
    def __init__(self, root, image_size, augment=True):
        paths = find_images(root)
        print("loading", len(paths), "resized images from", root)
        images = torch.zeros(len(paths), 3, image_size, image_size, dtype=torch.uint8)
        n = 0
        for i in range(len(paths)):
            try:
                img = np.array(Image.open(paths[i]).convert("RGB"))
                if img.shape[0] != image_size or img.shape[1] != image_size:
                    continue
                images[n] = torch.from_numpy(img).permute(2, 0, 1)
                n += 1
            except Exception as e:
                print("skipping", paths[i], e)
        self.images = images[:n]
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx].float() / 127.5 - 1.0
        if self.augment:
            # tissue has no canonical orientation: random flips + 90 degree rotations
            if torch.rand(1).item() < 0.5:
                x = x.flip(2)
            if torch.rand(1).item() < 0.5:
                x = x.flip(1)
            k = int(torch.randint(0, 4, (1,)).item())
            x = torch.rot90(x, k, dims=(1, 2))
        return x
