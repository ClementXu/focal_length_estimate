import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import random
class ETH3DUndistortedDataset(Dataset):
    def __init__(self, root, transform=None, split='train', val_ratio=0.1, seed=42):
        self.root = root
        self.base_transform = transform or transforms.ToTensor()
        self.target_size = (224, 224)
        self.padding_value = 0

        self.samples = self._collect_samples()
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_ratio))
        self.samples = self.samples[:split_idx] if split == 'train' else self.samples[split_idx:]

    def load_eth3d_intrinsics(self, cameras_txt_path, target_image_path):
        """
        自动根据图像实际分辨率从 ETH3D 的 cameras.txt 中选取匹配的 PINHOLE 相机内参。

        Parameters:
            cameras_txt_path (str): cameras.txt 文件路径
            target_image_path (str): 任意一张图像路径（用于获取分辨率）

        Returns:
            dict: 包含 fx, fy, cx, cy, width, height 的相机内参字典
        """
        from PIL import Image

        # 获取图像实际分辨率
        with Image.open(target_image_path) as img:
            width, height = img.size

        matched_intrinsics = None
        with open(cameras_txt_path, 'r') as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                tokens = line.strip().split()
                if len(tokens) < 8:
                    continue
                camera_id, model, w, h, fx, fy, cx, cy = tokens[:8]
                w, h = int(w), int(h)
                if model == "PINHOLE" and w == width and h == height:
                    matched_intrinsics = {
                        "fx": float(fx),
                        "fy": float(fy),
                        "cx": float(cx),
                        "cy": float(cy),
                        "width": w,
                        "height": h
                    }
                    break

        if matched_intrinsics is None:
            raise RuntimeError(f"No matching intrinsics found in {cameras_txt_path} for resolution {width}x{height}")

        return matched_intrinsics


    def _collect_samples(self):
        samples = []
        for scene in os.listdir(self.root):
            scene_path = os.path.join(self.root, scene)
            if not os.path.isdir(scene_path):
                continue
            img_dir = os.path.join(scene_path, 'images/dslr_images_undistorted/')
            intr_path = os.path.join(scene_path,"dslr_calibration_undistorted", 'cameras.txt')
            if not os.path.exists(img_dir) or not os.path.exists(intr_path):
                continue
            for fname in sorted(os.listdir(img_dir)):
                if fname.endswith('.JPG'):
                    img_path = os.path.join(img_dir, fname)
                    matched_intrinsics = self.load_eth3d_intrinsics(intr_path,img_path)
                    samples.append({
                        "image_path": img_path,
                        "intrinsics": {
                            "fx": matched_intrinsics["fx"],
                            "fy": matched_intrinsics["fy"],
                            "cx": matched_intrinsics["cx"],
                            "cy": matched_intrinsics["cy"],
                            "width": int(matched_intrinsics["width"]),
                            "height": int(matched_intrinsics["height"])
                        }
                    })
            # with open(intr_path) as f:
            #     for line in f:
            #         tokens = line.strip().split()
            #         if len(tokens) != 8:
            #             continue
            #         fname, fx, fy, cx, cy, width, height, _ = tokens
            #         samples.append({
            #             "image_path": os.path.join(img_dir, fname),
            #             "intrinsics": {
            #                 "fx": float(fx),
            #                 "fy": float(fy),
            #                 "cx": float(cx),
            #                 "cy": float(cy),
            #                 "width": int(width),
            #                 "height": int(height)
            #             }
            #         })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample['image_path']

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
            "dataset_name": "ETH3D_Undistorted"
        }