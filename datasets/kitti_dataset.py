import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import random

class KITTIDataset(Dataset):
    def __init__(self, root, transform=None, split='train', val_ratio=0.1, seed=42):
        self.root = root
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        self.samples = self._collect_samples()
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_ratio))
        self.samples = self.samples[:split_idx] if split == 'train' else self.samples[split_idx:]

    def _collect_samples(self):
        samples = []
        for date in os.listdir(self.root):
            date_dir = os.path.join(self.root, date)
            if not os.path.isdir(date_dir):
                continue
            for drive in os.listdir(date_dir):
                drive_dir = os.path.join(date_dir, drive)
                image_dir = os.path.join(drive_dir, 'image_02', 'data')
                calib_file = os.path.join(drive_dir, '..', drive.split('_drive')[0] + '_calib.txt')
                calib_file = os.path.abspath(calib_file)
                if not os.path.exists(image_dir) or not os.path.exists(calib_file):
                    continue
                for fname in sorted(os.listdir(image_dir)):
                    if fname.endswith('.png'):
                        samples.append((os.path.join(image_dir, fname), calib_file))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, calib_path = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img)

        with open(calib_path) as f:
            lines = f.readlines()
            P2_line = [l for l in lines if l.startswith('P2:')][0]
            P = list(map(float, P2_line.strip().split()[1:]))
            fx, fy = P[0], P[5]
            cx, cy = P[2], P[6]

        return {
            "img": img_tensor,
            "focal": torch.tensor([fx, fy], dtype=torch.float32),
            "cx_cy": torch.tensor([cx, cy], dtype=torch.float32),
            "dataset_name": "KITTI"
        }

# === datasets/kitti_raw_dataset.py ===

import os
import torch
import random
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class KITTIDatasetRaw(Dataset):
    def __init__(self, root, transform=None, split='train', val_ratio=0.1, seed=42, 
                 target_size=(224, 224), padding_mode='constant', padding_value=0):
        """
        KITTI Raw Dataset
        
        参数:
            root: KITTI原始数据集根目录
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
        
        # 基础transform（不含缩放）
        self.base_transform = transform or transforms.Compose([
            transforms.ToTensor()
        ])
        
        self.samples = self._collect_samples()
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_ratio))
        self.samples = self.samples[:split_idx] if split == 'train' else self.samples[split_idx:]

    def _collect_samples(self):
        samples = []
        for date in os.listdir(self.root):
            date_dir = os.path.join(self.root, date)
            if not os.path.isdir(date_dir):
                continue
            for drive in os.listdir(date_dir):
                drive_dir = os.path.join(date_dir, drive)
                image_dir = os.path.join(drive_dir, 'image_02', 'data')
                calib_path = os.path.join(date_dir, 'calib_cam_to_cam.txt')
                if not os.path.exists(image_dir) or not os.path.exists(calib_path):
                    continue
                for fname in sorted(os.listdir(image_dir)):
                    if fname.endswith('.png'):
                        img_path = os.path.join(image_dir, fname)
                        samples.append((img_path, calib_path))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, calib_path = self.samples[idx]
        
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
        padded_img = Image.new('RGB', self.target_size, 
                              (self.padding_value, self.padding_value, self.padding_value))
        
        # 计算填充位置（居中）
        pad_left = (self.target_size[0] - scaled_width) // 2
        pad_top = (self.target_size[1] - scaled_height) // 2
        
        # 粘贴缩放后的图像
        padded_img.paste(img, (pad_left, pad_top))
        
        # 6. 应用其他变换
        img_tensor = self.base_transform(padded_img)

        # 7. 读取相机标定参数
        with open(calib_path) as f:
            lines = f.readlines()
            P2_line = [l for l in lines if l.startswith('P_rect_02:')][0]
            P = list(map(float, P2_line.strip().split()[1:]))
            
            # 原始参数 (焦距和主点)
            fx, fy = P[0], P[5]
            cx, cy = P[2], P[6]
            
            # 8. 缩放内参
            scaled_fx = fx * scale
            scaled_fy = fy * scale
            scaled_cx = cx * scale + pad_left  # 考虑填充对主点的影响
            scaled_cy = cy * scale + pad_top    # 考虑填充对主点的影响

        return {
            "img": img_tensor,
            "original_size": torch.tensor([original_width, original_height]),
            "target_size": torch.tensor(self.target_size),
            "scale_factor": torch.tensor(scale),
            "padding_offset": torch.tensor([pad_left, pad_top]),
            "focal": torch.tensor([scaled_fx, scaled_fy], dtype=torch.float32),
            "cx_cy": torch.tensor([scaled_cx, scaled_cy], dtype=torch.float32),
            "dataset_name": "KITTI_RAW"
        }