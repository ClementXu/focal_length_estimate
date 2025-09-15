import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
import os
from PIL import Image
import json
import random
from torchvision import transforms

class UnifiedDataset(data.Dataset):
    """
    统一的多数据集适配器
    支持: KITTI, KITTI Raw, NYU Depth V2, SUN RGB-D, BlendedMVS
    """
    
    def __init__(self, cfg, split='train', target_size=(384, 1280)):
        self.cfg = cfg
        self.split = split
        self.target_size = target_size
        self.samples = []
        
        # 所有数据集共享的统一变换
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        ])
        
        # 深度图归一化参数
        self.depth_mean = 10.0
        self.depth_std = 20.0
        
        # 采样率控制
        self.sample_ratio = cfg.get("sample_ratio", 1.0)
        
        # 初始化数据集
        self._init_datasets()
        
    def _init_datasets(self):
        """初始化所有配置的数据集"""
        if self.cfg.get("use_kitti", False):
            self._load_kitti_dataset()
        
        if self.cfg.get("use_kitti_raw", False):
            self._load_kitti_raw_dataset()
            
        if self.cfg.get("use_nyu", False):
            self._load_nyu_dataset()
            
        if self.cfg.get("use_sunrgbd", False):
            self._load_sunrgbd_dataset()
            
        if self.cfg.get("use_blendedmvs", False):
            self._load_blendedmvs_dataset()
            
        # 如果需要，应用样本率
        if self.sample_ratio < 1.0:
            num_samples = int(len(self.samples) * self.sample_ratio)
            self.samples = random.sample(self.samples, num_samples)
            
        print(f"Loaded {len(self.samples)} samples from {len(self.used_datasets)} datasets")
        
    def _load_kitti_dataset(self):
        """加载标准KITTI深度数据集"""
        from datasets.kitti_dataset import KITTIDataset
        
        kitti_path = self.cfg["kitti_path"]
        split_args = {"split": self.split, "val_ratio": self.cfg.get("val_ratio", 0.1)}
        
        kitti_dataset = KITTIDataset(kitti_path, **split_args)
        
        # 转换为统一格式
        for i in range(len(kitti_dataset)):
            sample = kitti_dataset[i]
            item = {
                "dataset": "kitti",
                "image": sample["image"],
                "focal": torch.tensor([sample["calib"]["fx"], sample["calib"]["fy"]]),
                "depth": sample["depth"] if "depth" in sample else None
            }
            self.samples.append(item)
            
        self.used_datasets.add("kitti")
    
    def _load_kitti_raw_dataset(self):
        """加载KITTI Raw数据集"""
        from datasets.kitti_dataset import KITTIDatasetRaw
        
        raw_path = self.cfg["kitti_raw_path"]
        split_args = {"split": self.split, "val_ratio": self.cfg.get("val_ratio", 0.1)}
        
        raw_dataset = KITTIDatasetRaw(raw_path, **split_args)
        
        for i in range(len(raw_dataset)):
            sample = raw_dataset[i]
            self.samples.append({
                "dataset": "kitti_raw",
                "image": sample["image"],
                "focal": torch.tensor([sample["calib"]["fx"], sample["calib"]["fy"]]),
                "depth": sample["depth"] if "depth" in sample else None
            })
            
        self.used_datasets.add("kitti_raw")
    
    def _load_nyu_dataset(self):
        """加载NYU Depth V2数据集"""
        from datasets.nyu_dataset import NYUDepthV2Dataset
        
        nyu_path = self.cfg["nyu_path"]
        nyu_dataset = NYUDepthV2Dataset(nyu_path, split=self.split)
        
        for i in range(len(nyu_dataset)):
            sample = nyu_dataset[i]
            # NYU提供内参矩阵，从中提取焦距
            fx = sample["intrinsics"][0, 0]
            fy = sample["intrinsics"][1, 1]
            
            self.samples.append({
                "dataset": "nyu",
                "image": sample["image"],
                "focal": torch.tensor([fx, fy]),
                "depth": sample["depth"]
            })
            
        self.used_datasets.add("nyu")
    
    def _load_sunrgbd_dataset(self):
        """加载SUN RGB-D数据集"""
        from datasets.sunrgbd_dataset import SUNRGBDDataset
        
        sunrgbd_path = self.cfg["sunrgbd_path"]
        intrinsics_path = self.cfg["sunrgbd_intrinsics"]
        split_args = {"split": self.split, "val_ratio": self.cfg.get("val_ratio", 0.1)}
        
        sun_dataset = SUNRGBDDataset(sunrgbd_path, intrinsics_path, **split_args)
        
        for i in range(len(sun_dataset)):
            sample = sun_dataset[i]
            self.samples.append({
                "dataset": "sunrgbd",
                "image": sample["image"],
                "focal": sample["focal"],
                "depth": sample["depth"]
            })
            
        self.used_datasets.add("sunrgbd")
    
    def _load_blendedmvs_dataset(self):
        """加载BlendedMVS数据集"""
        from datasets.blendedmvs_dataset import BlendedMVSDataset
        
        blended_path = self.cfg["blendedmvs_path"]
        split_args = {"split": self.split, "val_ratio": self.cfg.get("val_ratio", 0.1)}
        
        blended_dataset = BlendedMVSDataset(blended_path, **split_args)
        
        for i in range(len(blended_dataset)):
            sample = blended_dataset[i]
            self.samples.append({
                "dataset": "blendedmvs",
                "image": sample["image"],
                "focal": sample["focal"],
                "depth": sample["depth"]
            })
            
        self.used_datasets.add("blendedmvs")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 统一处理图像
        image = self._process_image(sample["image"])
        
        # 统一处理深度图（如果可用）
        depth = None
        if sample["depth"] is not None:
            depth = self._process_depth(sample["depth"])
            
        # 统一焦距格式
        focal = sample["focal"]
        
        return {
            "image": image,
            "focal": focal,
            "depth": depth,
            "dataset": sample["dataset"]  # 用于调试或特定处理
        }
    
    def _process_image(self, img):
        """
        统一图像处理：
        1. 确保为PIL.Image或np.ndarray
        2. 调整到目标尺寸
        3. 应用标准变换
        """
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        elif not isinstance(img, Image.Image):
            raise ValueError("Unsupported image type")
            
        # 调整尺寸 - 保持纵横比进行中心裁剪
        orig_w, orig_h = img.size
        target_w, target_h = self.target_size
        
        # 计算调整大小后的尺寸，保持纵横比
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        img = img.resize((new_w, new_h), Image.BILINEAR)
        
        # 中心裁剪到目标尺寸
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))
        
        # 应用变换
        img = self.transform(img)
        
        # 记录缩放因子 - 用于深度图处理
        self.scale_factor = scale
        
        return img
    
    def _process_depth(self, depth):
        """
        统一深度图处理：
        1. 确保数据为浮点类型（单位：米）
        2. 调整到目标尺寸（使用最近邻插值）
        3. 归一化处理
        """
        # 转换深度图为numpy数组
        if isinstance(depth, torch.Tensor):
            depth_np = depth.numpy()
        elif isinstance(depth, np.ndarray):
            depth_np = depth.copy()
        elif isinstance(depth, Image.Image):
            depth_np = np.array(depth).astype(np.float32)
        else:
            raise ValueError("Unsupported depth type")
        
        # 将无效深度值设置为0
        depth_np[depth_np <= 0] = 0
        
        # 创建PIL图像用于调整尺寸
        depth_img = Image.fromarray(depth_np)
        
        # 应用相同的缩放和裁剪
        orig_w, orig_h = depth_img.size
        
        # 计算新尺寸（与图像处理相同）
        target_w, target_h = self.target_size
        new_w = int(orig_w * self.scale_factor)
        new_h = int(orig_h * self.scale_factor)
        depth_img = depth_img.resize((new_w, new_h), Image.NEAREST)  # 最近邻插值保持精度
        
        # 中心裁剪
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        depth_img = depth_img.crop((left, top, left + target_w, top + target_h))
        
        # 转换回Tensor并归一化
        depth_tensor = torch.from_numpy(np.array(depth_img))
        depth_tensor[depth_tensor <= 0] = 0  # 确保负值为0
        
        # 归一化深度图 (0-50米范围压缩到0-1)
        depth_tensor = torch.clamp(depth_tensor, 0, 50)  # 限制有效范围
        depth_tensor = (depth_tensor - self.depth_mean) / self.depth_std
        
        return depth_tensor.unsqueeze(0)  # 添加通道维度