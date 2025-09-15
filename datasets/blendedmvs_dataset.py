import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import random

class BlendedMVSDataset(Dataset):
    def __init__(self, root, transform=None, split='train', val_ratio=0.1, seed=42,
                 target_size=(224, 224), padding_mode='constant', padding_value=0):
        """
        BlendedMVSDataset
        
        参数:
            root: 数据集根目录
            transform: 图像变换（不包含缩放）
            split: 'train' 或 'val'
            val_ratio: 验证集比例
            seed: 随机种子
            target_size: 目标图像尺寸 (宽, 高)
            padding_mode: 填充模式 ('constant', 'edge', 'reflect'等)
            padding_value: 填充值 (当使用constant填充时)
        """
        self.root = root
        self.target_size = target_size
        self.padding_mode = padding_mode
        self.padding_value = padding_value
        
        # 基础transform（不含缩放和填充）
        self.base_transform = transform or transforms.Compose([
            transforms.ToTensor()
        ])
        
        self.scenes = sorted(os.listdir(root))
        self.samples = self._build_samples()
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_ratio))
        self.samples = self.samples[:split_idx] if split == 'train' else self.samples[split_idx:]

    def _build_samples(self):
        samples = []
        for scene in self.scenes:
            img_dir = os.path.join(self.root, scene, 'blended_images')
            cam_dir = os.path.join(self.root, scene, 'cams')
            if not os.path.exists(img_dir) or not os.path.exists(cam_dir):
                continue
            for i in range(49):
                img_path = os.path.join(img_dir, f"{i:08d}.jpg")
                cam_path = os.path.join(cam_dir, f"{i:08d}_cam.txt")
                if os.path.exists(img_path) and os.path.exists(cam_path):
                    samples.append((img_path, cam_path))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, cam_path = self.samples[idx]
        
        # 1. 打开图像并记录原始尺寸
        img = Image.open(img_path).convert('RGB')
        original_width, original_height = img.size
        
        # 2. 计算缩放比例（保持宽高比）
        # 选择较短的边作为基准进行缩放
        scale = min(self.target_size[0] / original_width, self.target_size[1] / original_height)
        
        # 3. 计算缩放后的尺寸
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        
        # 4. 缩放图像（保持宽高比）
        img = img.resize((scaled_width, scaled_height), Image.LANCZOS)
        
        # 5. 创建填充后的图像
        padded_img = Image.new('RGB', self.target_size, (0, 0, 0))
        
        # 计算填充位置（居中）
        pad_left = (self.target_size[0] - scaled_width) // 2
        pad_top = (self.target_size[1] - scaled_height) // 2
        
        # 粘贴缩放后的图像
        padded_img.paste(img, (pad_left, pad_top))
        
        # 6. 应用其他变换
        img_tensor = self.base_transform(padded_img)

        # 7. 读取相机内参
        with open(cam_path) as f:
            lines = f.readlines()
            intrinsics = [[float(v) for v in line.strip().split()] for line in lines[7:9]]
            fx, fy = intrinsics[0][0], intrinsics[1][1]
            cx, cy = intrinsics[0][2], intrinsics[1][2]
            
            # 8. 缩放内参
            scaled_fx = fx * scale
            scaled_fy = fy * scale
            scaled_cx = cx * scale + pad_left  # 考虑填充对主点的影响
            scaled_cy = cy * scale + pad_top   # 考虑填充对主点的影响

        return {
            "img": img_tensor,
            "original_size": torch.tensor([original_width, original_height]),
            "target_size": torch.tensor(self.target_size),
            "scale_factor": torch.tensor(scale),
            "padding_offset": torch.tensor([pad_left, pad_top]),
            "focal": torch.tensor([scaled_fx, scaled_fy], dtype=torch.float32),
            "cx_cy": torch.tensor([scaled_cx, scaled_cy], dtype=torch.float32),
            "dataset_name": "BlendedMVS"
        }