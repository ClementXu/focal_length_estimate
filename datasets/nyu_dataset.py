import os
import torch
import random
import h5py
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import warnings

class NYUDepthV2Dataset(Dataset):
    def __init__(self, root, split='train', transform=None, 
                 target_size=(224, 224), padding_mode='constant', padding_value=0):
        self.root = root
        self.split = split
        self.target_size = target_size
        self.padding_mode = padding_mode
        self.padding_value = padding_value
        
        # 基础transform（不含缩放）
        self.base_transform = transform or transforms.Compose([
            transforms.ToTensor()
        ])
        
        # 标准NYU Depth V2内参参数 (640x480分辨率)
        self.standard_intrinsics = np.array([
            [5.8262448167737955e+02, 0, 3.1304475870804731e+02],
            [0, 5.8269103270988637e+02, 2.3844389626620386e+02],
            [0, 0, 1]
        ])
        
        # 获取所有HDF5文件路径
        split_dir = os.path.join(root, split)
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"{split} directory not found in {root}")
            
        self.file_paths = []
        for scene_dir in os.listdir(split_dir):
            scene_path = os.path.join(split_dir, scene_dir)
            if not os.path.isdir(scene_path):
                continue
                
            for file in os.listdir(scene_path):
                if file.endswith('.h5'):
                    file_path = os.path.join(scene_path, file)
                    self.file_paths.append(file_path)
        
        if not self.file_paths:
            raise RuntimeError(f"No .h5 files found in {split_dir}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        
        try:
            with h5py.File(file_path, 'r') as f:
                # 提取图像数据 - 形状应为 (3, 480, 640)
                image = np.array(f['rgb'])
                
                # 提取深度数据
                depth = np.array(f['depth'])
                
                # 获取内参参数
                intrinsics = np.array(f['K']) if 'K' in f else self.standard_intrinsics
                
                # 打印调试信息（可选）
                # print(f"Processing file: {file_path}")
                # print(f"Image shape: {image.shape}, dtype: {image.dtype}")
                # print(f"Depth shape: {depth.shape}, dtype: {depth.dtype}")
                # print(f"Intrinsics: {intrinsics}")
        except Exception as e:
            warnings.warn(f"Error loading {file_path}: {str(e)}")
            # 创建占位符数据
            image = np.zeros((3, 480, 640), dtype=np.uint8)
            depth = np.zeros((480, 640), dtype=np.float32)
            intrinsics = self.standard_intrinsics
        
        # 转换图像形状：从 (3, 480, 640) 到 (480, 640, 3)
        try:
            # 首先转置为 (480, 640, 3)
            image = image.transpose(1, 2, 0)
            
            # 如果数据类型是浮点数，转换为uint8
            if image.dtype in [np.float32, np.float64]:
                # 假设图像在0-1范围内
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # 创建PIL图像
            img = Image.fromarray(image)
        except Exception as e:
            warnings.warn(f"Error creating image from data: {str(e)}")
            # 创建空图像作为回退
            img = Image.new('RGB', (640, 480), (128, 128, 128))
        
        # 获取原始尺寸（640x480）
        original_width, original_height = 640, 480
        
        # 计算缩放比例（保持宽高比）
        scale = min(self.target_size[0] / original_width, 
                   self.target_size[1] / original_height)
        
        # 计算缩放后的尺寸
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        
        # 缩放图像（保持宽高比）
        img = img.resize((scaled_width, scaled_height), Image.LANCZOS)
        
        # 创建填充后的图像
        padded_img = Image.new('RGB', self.target_size, 
                              (self.padding_value, self.padding_value, self.padding_value))
        
        # 计算填充位置（居中）
        pad_left = (self.target_size[0] - scaled_width) // 2
        pad_top = (self.target_size[1] - scaled_height) // 2
        
        # 粘贴缩放后的图像
        padded_img.paste(img, (pad_left, pad_top))
        
        # 应用其他变换
        img_tensor = self.base_transform(padded_img)
        
        # 确保内参矩阵正确
        if intrinsics.size < 9:  # 确保有9个元素
            intrinsics = self.standard_intrinsics
        
        # 从内参矩阵获取值
        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]
        
        # 缩放内参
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
            "dataset_name": "NYUDepthV2"
        }