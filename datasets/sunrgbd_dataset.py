import json
import os
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
class SUNRGBDDataset(Dataset):
    def __init__(self, root, intrinsics_file, transform=None, split='train', val_ratio=0.1, seed=42):
        self.root = root
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        all_paths = sorted([os.path.join(root, 'images', f) 
                            for f in os.listdir(os.path.join(root, 'images')) if f.endswith('.jpg')])
        random.seed(seed)
        random.shuffle(all_paths)
        split_idx = int(len(all_paths) * (1 - val_ratio))
        self.image_paths = all_paths[:split_idx] if split == 'train' else all_paths[split_idx:]

        with open(intrinsics_file, 'r') as f:
            self.intrinsics = json.load(f)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_name = os.path.basename(img_path)
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img)

        cam_params = self.intrinsics[img_name]  # format: {"fx": .., "fy": .., "cx": .., "cy": ..}
        fx, fy, cx, cy = cam_params['fx'], cam_params['fy'], cam_params['cx'], cam_params['cy']

        return {
            "img": img_tensor,
            "focal": torch.tensor([fx, fy], dtype=torch.float32),
            "cx_cy": torch.tensor([cx, cy], dtype=torch.float32),
            "dataset_name": "SUNRGBD"
        }
