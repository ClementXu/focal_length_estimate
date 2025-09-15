import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import random
class MegaDepth1500(Dataset):
    def __init__(self, root, view_txt_file, transform=None, split='train', val_ratio=0.1, seed=42):
        self.root = root
        self.base_transform = transform or transforms.ToTensor()
        self.target_size = (224, 224)
        self.padding_value = 0

        self.samples = self._parse_view_txt(view_txt_file)
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_ratio))
        self.samples = self.samples[:split_idx] if split == 'train' else self.samples[split_idx:]

    def _parse_view_txt(self, filepath):
        samples = []
        file = os.path.join(self.root,filepath)
        with open(file, 'r') as f:
            for line in f:
                tokens = line.strip().split()
                if len(tokens) < 15:
                    continue
                img_path = tokens[0]
                fx, fy, cx, cy = float(tokens[16]), float(tokens[17]), float(tokens[18]), float(tokens[19])
                samples.append({
                    "image_path": img_path,
                    "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
                })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.root,"images", sample['image_path'])

        img = Image.open(img_path).convert('RGB')
        original_width, original_height = img.size

        scale = min(self.target_size[0] / original_width, self.target_size[1] / original_height)
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        img = img.resize((scaled_width, scaled_height), Image.LANCZOS)

        padded_img = Image.new('RGB', self.target_size, (self.padding_value,) * 3)
        pad_left = (self.target_size[0] - scaled_width) // 2
        pad_top = (self.target_size[1] - scaled_height) // 2
        padded_img.paste(img, (pad_left, pad_top))

        img_tensor = self.base_transform(padded_img)

        fx, fy = sample['intrinsics']['fx'], sample['intrinsics']['fy']
        cx, cy = sample['intrinsics']['cx'], sample['intrinsics']['cy']

        scaled_fx = fx * scale
        scaled_fy = fy * scale
        scaled_cx = cx * scale + pad_left
        scaled_cy = cy * scale + pad_top

        return {
            "img": img_tensor,
            "original_size": torch.tensor([original_width, original_height]),
            "target_size": torch.tensor(self.target_size),
            "scale_factor": torch.tensor(scale),
            "padding_offset": torch.tensor([pad_left, pad_top]),
            "focal": torch.tensor([scaled_fx, scaled_fy], dtype=torch.float32),
            "cx_cy": torch.tensor([scaled_cx, scaled_cy], dtype=torch.float32),
            "dataset_name": "MegaDepthView"
        }