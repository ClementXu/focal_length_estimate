import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os
import argparse
import matplotlib.pyplot as plt
import csv
import torchvision.transforms as transforms
from collections import OrderedDict
from tqdm import tqdm
import torch.nn.functional as F
import torchvision.transforms as T
class FocalEstimatorInference:
    """
    相机内参预测推理器 - 预测焦距(fx, fy)和主点(cx, cy)
    """
    
    def __init__(self, model_path, target_size=(384, 1280), padding_value=0):
        """
        初始化推理器
        
        参数:
            model_path: 训练好的模型路径
            target_size: 目标图像尺寸 (高, 宽)
            padding_value: 填充值 (0-255)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.target_size = target_size
        self.padding_value = padding_value
        
        # 基础变换
        self.base_transform = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], 
            #                      std=[0.229, 0.224, 0.225])
        ])
        
        # 模型输出维度探测
        self.output_dim = self._detect_output_dim()
        print(f"Model output dimension detected: {self.output_dim}")
        if self.output_dim != 4:
            print(f"Warning: Expected output dimension 4, got {self.output_dim}. "
                  "Make sure your model predicts [fx, fy, cx, cy].")
    
    def _load_model(self, model_path):
        """加载训练好的模型"""
        from model.focal_estimator import FocalEstimator
        model = FocalEstimator()
        
        # 确保最后一层输出4个值（焦距+主点）
        if hasattr(model, 'last_layer'):
            model.last_layer = torch.nn.Linear(model.last_layer.in_features, 4)
        else:
            # 如果模型没有明确命名的最后一层，需要检查结构
            print("Warning: Could not locate model's last layer. "
                  "Ensure it outputs 4 values.")
        
        # 加载整个检查点
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 检查是否是多键检查点（包含model_state_dict键）
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # 如果检查点直接是模型状态字典
            state_dict = checkpoint
        
        # 处理可能的并行训练保存的模型
        if list(state_dict.keys())[0].startswith('module.'):
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]  # 去掉 'module.'
                new_state_dict[name] = v
            state_dict = new_state_dict
        
        # 加载状态字典到模型
        try:
            model.load_state_dict(state_dict, strict=True)
            print("Model loaded successfully with strict=True.")
        except RuntimeError as e:
            print(f"Strict loading failed: {e}. Trying non-strict loading...")
            model.load_state_dict(state_dict, strict=False)
        
        model = model.to(self.device)
        model.eval()  # 设为评估模式
        return model
    
    def _detect_output_dim(self):
        """探测模型输出维度"""
        # 创建虚拟输入（尺寸需与target_size匹配）
        dummy_input = torch.randn(1, 3, *self.target_size[::-1]).to(self.device)
        
        with torch.no_grad():
            output = self.model(dummy_input)
            
        return output.shape[1]
    
    def preprocess_image(self, image_path):
        """执行与训练完全相同的预处理步骤"""
        # 1. 打开图像并记录原始尺寸
        img = Image.open(image_path).convert('RGB')
        original_width, original_height = img.size
        
        # 2. 计算缩放比例（保持宽高比）
        target_height, target_width = self.target_size
        width_ratio = target_width / original_width
        height_ratio = target_height / original_height
        
        # 选择最小的缩放比例，确保图像能完整放入目标尺寸
        scale = min(width_ratio, height_ratio)
        
        # 3. 计算缩放后的尺寸
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        
        # 4. 缩放图像（保持宽高比）
        img = img.resize((scaled_width, scaled_height), Image.LANCZOS)
        
        # 5. 创建填充后的图像
        padded_img = Image.new('RGB', (target_width, target_height), 
                              (self.padding_value, self.padding_value, self.padding_value))
        
        # 计算填充位置（居中）
        pad_left = (target_width - scaled_width) // 2
        pad_top = (target_height - scaled_height) // 2
        
        # 粘贴缩放后的图像
        padded_img.paste(img, (pad_left, pad_top))
        
        # 6. 应用变换
        img_tensor = self.base_transform(padded_img)
        
        return {
            "tensor": img_tensor,
            "original_size": (original_width, original_height),
            "scaled_size": (scaled_width, scaled_height),
            "scale_factor": scale,
            "padding_offset": (pad_left, pad_top)
        }

    def preprocess_tensor(self, img_tensor):
        """
        执行与训练完全相同的预处理步骤，但完全使用张量操作
        
        参数:
            img_tensor: 输入图像张量 (C, H, W)
            
        返回:
            dict: 包含处理后的张量及相关信息
        """
        # 获取原始尺寸
        original_height, original_width = img_tensor.shape[1], img_tensor.shape[2]
        original_size = (original_width, original_height)
        
        # 目标尺寸
        target_height, target_width = self.target_size
        
        # 计算缩放比例（保持宽高比）
        width_ratio = target_width / original_width
        height_ratio = target_height / original_height
        scale = min(width_ratio, height_ratio)
        
        # 计算缩放后的尺寸
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        scaled_size = (scaled_width, scaled_height)
        
        # 使用双线性插值缩放张量 (保持宽高比)
        # 使用align_corners=True确保更好的位置准确性
        img_tensor = F.interpolate(img_tensor.unsqueeze(0), 
                                size=(scaled_height, scaled_width), 
                                mode='bilinear', 
                                align_corners=True).squeeze(0)
        
        # 计算填充位置（居中）
        pad_left = (target_width - scaled_width) // 2
        pad_right = target_width - scaled_width - pad_left
        pad_top = (target_height - scaled_height) // 2
        pad_bottom = target_height - scaled_height - pad_top
        padding_offset = (pad_left, pad_top)
        
        # 创建填充后的张量（使用指定的填充值）
        padded_img = torch.ones((img_tensor.shape[0], target_height, target_width), 
                            device=img_tensor.device) * self.padding_value
        
        # 将缩放后的图像放入填充张量中
        padded_img[:, pad_top:pad_top+scaled_height, pad_left:pad_left+scaled_width] = img_tensor
        
        # 应用base_transform（假设这是张量操作）
        # if self.base_transform is not None:
        #     transformed_img = self.base_transform(padded_img)
        # else:
        transformed_img = padded_img
        
        return {
            "tensor": transformed_img,
            "original_size": original_size,
            "scaled_size": scaled_size,
            "scale_factor": scale,
            "padding_offset": padding_offset,
            "pad_left": pad_left,
            "pad_right": pad_right,
            "pad_top": pad_top,
            "pad_bottom": pad_bottom
        }

    def predict(self, image_path):
        """对单张图像进行预测，返回焦距和主点"""
        # 执行预处理
        preprocessed = self.preprocess_image(image_path)
        input_tensor = preprocessed["tensor"].unsqueeze(0).to(self.device)
        
        # 运行模型推理
        with torch.no_grad():
            output = self.model(input_tensor)
        
        # 提取预测值 (fx, fy, cx, cy)
        pred_values = output.squeeze().cpu().numpy()
        
        # 获取预处理参数
        scale = preprocessed["scale_factor"]
        pad_left, pad_top = preprocessed["padding_offset"]
        
        # 提取缩放后的预测值
        if self.output_dim == 4:
            pred_fx_scaled, pred_fy_scaled, pred_cx_scaled, pred_cy_scaled = pred_values
        else:
            # 兼容旧模型（只预测焦距）
            print("Warning: Model output dimension is not 4. Only focal lengths will be processed.")
            pred_fx_scaled, pred_fy_scaled = pred_values[:2]
            pred_cx_scaled, pred_cy_scaled = preprocessed["scaled_size"][0]//2, preprocessed["scaled_size"][1]//2
        
        # 恢复到原始尺寸的焦距和主点
        pred_fx_original = pred_fx_scaled / scale
        pred_fy_original = pred_fy_scaled / scale
        
        # 主点需要减去填充偏移后再缩放
        pred_cx_original = (pred_cx_scaled - pad_left) / scale
        pred_cy_original = (pred_cy_scaled - pad_top) / scale
        
        # 处理负值（如果发生偏移）
        pred_cx_original = max(0, pred_cx_original)
        pred_cy_original = max(0, pred_cy_original)
        
        return {
            "image_path": image_path,
            "original_size": preprocessed["original_size"],
            "scaled_size": preprocessed["scaled_size"],
            "scale_factor": preprocessed["scale_factor"],
            "padding_offset": preprocessed["padding_offset"],
            "predicted_values_scaled": {
                "fx": pred_fx_scaled,
                "fy": pred_fy_scaled,
                "cx": pred_cx_scaled,
                "cy": pred_cy_scaled
            },
            "predicted_values_original": {
                "fx": pred_fx_original,
                "fy": pred_fy_original,
                "cx": pred_cx_original,
                "cy": pred_cy_original
            }
        }

    def predict_image(self, img):
        """
        对单张图像进行预测，返回焦距和主点（完全张量实现）
        
        参数:
            img: 可以是PIL图像或张量 (C, H, W)
            
        返回:
            dict: 包含预测值和预处理信息
        """
        # 转换输入为张量并移至设备
        if not torch.is_tensor(img):
            # 如果是PIL图像，转换为张量
            tensor = self.base_transform(img).to(self.device)
        else:
            # 确保张量在正确设备和范围 [0,1]
            tensor = img.to(self.device)
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
        
        # 执行张量化预处理
        preprocessed = self.preprocess_tensor(tensor)
        input_tensor = preprocessed["tensor"].unsqueeze(0)  # (1, C, H, W)
        
        output = self.model(input_tensor)
        
        # 确保输出形状正确
        output = output.squeeze(0)  # 移除批量维度
        
        # 提取张量化预测值（保持在GPU）
        if self.output_dim == 4:
            pred_fx_scaled, pred_fy_scaled, pred_cx_scaled, pred_cy_scaled = output
        else:
            # 兼容旧模型（只预测焦距）
            if self.verbose:
                print("Warning: Model output dimension is not 4. Only focal lengths will be processed.")
            pred_fx_scaled, pred_fy_scaled = output[:2]
            
            # 计算估计的主点（在预处理图像中心）
            scaled_size_tensor = torch.tensor(preprocessed["scaled_size"], 
                                            device=self.device, dtype=torch.float32)
            pad_left_tensor = torch.tensor(preprocessed["padding_offset"][0], 
                                        device=self.device, dtype=torch.float32)
            pad_top_tensor = torch.tensor(preprocessed["padding_offset"][1], 
                                        device=self.device, dtype=torch.float32)
            pred_cx_scaled = pad_left_tensor + scaled_size_tensor[0] / 2.0
            pred_cy_scaled = pad_top_tensor + scaled_size_tensor[1] / 2.0
        
        # 转换为张量操作
        scale_tensor = torch.tensor(preprocessed["scale_factor"], 
                                device=self.device, dtype=torch.float32)
        
        # 原始尺寸张量
        orig_width, orig_height = preprocessed["original_size"]
        orig_size_tensor = torch.tensor([orig_width, orig_height], 
                                    device=self.device, dtype=torch.float32)
        
        # 恢复到原始尺寸的焦距和主点（完全张量计算）
        pred_fx_original = pred_fx_scaled / scale_tensor
        pred_fy_original = pred_fy_scaled / scale_tensor
        
        # 主点减去填充偏移后再缩放
        pad_left, pad_top = preprocessed["padding_offset"]
        pad_left_tensor = torch.tensor(pad_left, device=self.device, dtype=torch.float32)
        pad_top_tensor = torch.tensor(pad_top, device=self.device, dtype=torch.float32)
        
        pred_cx_original = (pred_cx_scaled - pad_left_tensor) / scale_tensor
        pred_cy_original = (pred_cy_scaled - pad_top_tensor) / scale_tensor
        
        # 应用Clamping确保主点在图像范围内（使用GPU操作）
        pred_cx_original = torch.clamp(pred_cx_original, min=0, max=orig_width)
        pred_cy_original = torch.clamp(pred_cy_original, min=0, max=orig_height)
        
        # 收集所有值并转换为Python原生类型
        def to_python(item):
            if torch.is_tensor(item):
                return item.item() if item.numel() == 1 else item.tolist()
            return item
        
        # 返回结果字典（现在可以安全地转移到CPU）
        result = {
            "original_size": to_python(preprocessed["original_size"]),
            "scaled_size": to_python(preprocessed["scaled_size"]),
            "scale_factor": to_python(preprocessed["scale_factor"]),
            "padding_offset": to_python(preprocessed["padding_offset"]),
            "predicted_values_scaled": {
                "fx": to_python(pred_fx_scaled),
                "fy": to_python(pred_fy_scaled),
                "cx": to_python(pred_cx_scaled),
                "cy": to_python(pred_cy_scaled)
            },
            "predicted_values_original": {
                "fx": to_python(pred_fx_original),
                "fy": to_python(pred_fy_original),
                "cx": to_python(pred_cx_original),
                "cy": to_python(pred_cy_original)
            }
        }
        
        return result

    def visualize_preprocessing(self, image_path, output_path=None):
        """可视化预处理步骤"""
        # 获取预处理结果
        preprocessed = self.preprocess_image(image_path)
        original_img = Image.open(image_path)
        
        # 创建3x1的画布
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. 原始图像
        axes[0].imshow(original_img)
        axes[0].set_title(f"Original Image\nSize: {preprocessed['original_size']}")
        axes[0].axis('off')
        
        # 2. 缩放后的图像（无填充）
        scaled_img = original_img.resize(preprocessed['scaled_size'], Image.LANCZOS)
        axes[1].imshow(scaled_img)
        axes[1].set_title(f"Scaled Image\nSize: {preprocessed['scaled_size']}\nScale: {preprocessed['scale_factor']:.4f}")
        axes[1].axis('off')
        
        # 3. 最终输入模型的图像（填充后）
        # 从tensor重建PIL图像（需反归一化）
        img_tensor = preprocessed["tensor"].clone()
        
        # 如果有归一化，需要反归一化
        if hasattr(self, 'normalize') and self.normalize:
            for t, m, s in zip(img_tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]):
                t.mul_(s).add_(m)
                
        img_tensor = torch.clamp(img_tensor, 0, 1)
        final_img = transforms.ToPILImage()(img_tensor)
        
        # 创建带有填充区域指示的副本
        padded_img = final_img.copy()
        
        # 标记填充区域（仅用于可视化）
        if preprocessed["padding_offset"][0] > 0 or preprocessed["padding_offset"][1] > 0:
            from PIL import ImageDraw
            draw = ImageDraw.Draw(padded_img)
            
            # 左填充
            if preprocessed["padding_offset"][0] > 0:
                draw.rectangle([(0, 0), (preprocessed["padding_offset"][0]-1, self.target_size[1]-1)], 
                               fill="red", outline="red", width=1)
                draw.rectangle([(self.target_size[1]-preprocessed["padding_offset"][0], 0), 
                                (self.target_size[1]-1, self.target_size[0]-1)], 
                               fill="red", outline="red", width=1)
            
            # 上下填充
            if preprocessed["padding_offset"][1] > 0:
                draw.rectangle([(0, 0), (self.target_size[1]-1, preprocessed["padding_offset"][1]-1)], 
                               fill="blue", outline="blue", width=1)
                draw.rectangle([(0, self.target_size[0]-preprocessed["padding_offset"][1]), 
                                (self.target_size[1]-1, self.target_size[0]-1)], 
                               fill="blue", outline="blue", width=1)
        
        axes[2].imshow(padded_img)
        axes[2].set_title(f"Preprocessed Image\nTarget Size: {self.target_size}\nPadding: {preprocessed['padding_offset']}")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Preprocessing visualization saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def predict_directory(self, directory_path, output_csv=None):
        """对目录中的所有图像进行预测"""
        results = []
        
        # 获取支持的图像扩展名
        supported_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = [f for f in os.listdir(directory_path) 
                      if any(f.lower().endswith(ext) for ext in supported_exts)]
        
        if not image_files:
            print(f"No images found in directory: {directory_path}")
            return results
        
        # 使用进度条
        for filename in tqdm(sorted(image_files), desc="Processing Images"):
            image_path = os.path.join(directory_path, filename)
            try:
                result = self.predict(image_path)
                results.append(result)
                
                # 打印结果摘要
                scaled_vals = result["predicted_values_scaled"]
                orig_vals = result["predicted_values_original"]
                
                print(f"\nProcessed {filename}:")
                print(f"  Scaled: fx={scaled_vals['fx']:.2f}, fy={scaled_vals['fy']:.2f}, "
                      f"cx={scaled_vals['cx']:.2f}, cy={scaled_vals['cy']:.2f}")
                print(f"  Original: fx={orig_vals['fx']:.2f}, fy={orig_vals['fy']:.2f}, "
                      f"cx={orig_vals['cx']:.2f}, cy={orig_vals['cy']:.2f}")
                
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
        
        # 可选：保存结果到CSV
        if output_csv:
            self._save_results_to_csv(results, output_csv)
        
        return results
    
    def _save_results_to_csv(self, results, output_path):
        """将结果保存到CSV文件"""
        fieldnames = [
            'image_path', 
            'original_width', 
            'original_height',
            'scaled_width',
            'scaled_height',
            'scale_factor',
            'padding_left',
            'padding_top',
            'predicted_fx_scaled',
            'predicted_fy_scaled',
            'predicted_cx_scaled',
            'predicted_cy_scaled',
            'predicted_fx_original',
            'predicted_fy_original',
            'predicted_cx_original',
            'predicted_cy_original'
        ]
        
        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in results:
                scaled = result["predicted_values_scaled"]
                original = result["predicted_values_original"]
                
                row = {
                    'image_path': result["image_path"],
                    'original_width': result["original_size"][0],
                    'original_height': result["original_size"][1],
                    'scaled_width': result["scaled_size"][0],
                    'scaled_height': result["scaled_size"][1],
                    'scale_factor': result["scale_factor"],
                    'padding_left': result["padding_offset"][0],
                    'padding_top': result["padding_offset"][1],
                    'predicted_fx_scaled': scaled["fx"],
                    'predicted_fy_scaled': scaled["fy"],
                    'predicted_cx_scaled': scaled["cx"],
                    'predicted_cy_scaled': scaled["cy"],
                    'predicted_fx_original': original["fx"],
                    'predicted_fy_original': original["fy"],
                    'predicted_cx_original': original["cx"],
                    'predicted_cy_original': original["cy"],
                }
                writer.writerow(row)
        
        print(f"Results saved to {output_path}")
    
    def visualize_intrinsics_distribution(self, results, output_path=None):
        """可视化相机内参分布"""
        plt.figure(figsize=(18, 10))
        
        # 提取原始相机内参值
        orig_fx = [r["predicted_values_original"]["fx"] for r in results]
        orig_fy = [r["predicted_values_original"]["fy"] for r in results]
        orig_cx = [r["predicted_values_original"]["cx"] for r in results]
        orig_cy = [r["predicted_values_original"]["cy"] for r in results]
        widths = [r["original_size"][0] for r in results]
        heights = [r["original_size"][1] for r in results]
        
        # 1. 焦距分布
        plt.subplot(2, 3, 1)
        plt.hist(orig_fx, bins=30, alpha=0.5, label='fx')
        plt.hist(orig_fy, bins=30, alpha=0.5, label='fy')
        plt.title('Original Focal Length Distribution')
        plt.xlabel('Focal Length (pixels)')
        plt.ylabel('Count')
        plt.legend()
        plt.grid(True)
        
        # 2. 焦距比 fx/fy
        plt.subplot(2, 3, 2)
        ratios = [fx/fy for fx, fy in zip(orig_fx, orig_fy)]
        plt.hist(ratios, bins=30, alpha=0.7, color='purple')
        plt.title('Focal Length Ratio (fx/fy) Distribution')
        plt.xlabel('Ratio (fx/fy)')
        plt.ylabel('Count')
        plt.grid(True)
        
        # 3. 主点分布
        plt.subplot(2, 3, 3)
        plt.hist(orig_cx, bins=30, alpha=0.5, label='cx')
        plt.hist(orig_cy, bins=30, alpha=0.5, label='cy')
        plt.title('Principal Point Distribution')
        plt.xlabel('Principal Point Coordinate (pixels)')
        plt.ylabel('Count')
        plt.legend()
        plt.grid(True)
        
        # 4. 主点相对位置 (cx/w, cy/h)
        plt.subplot(2, 3, 4)
        cx_relative = [cx/w for cx, w in zip(orig_cx, widths)]
        cy_relative = [cy/h for cy, h in zip(orig_cy, heights)]
        
        plt.hist(cx_relative, bins=30, alpha=0.5, label='cx/width')
        plt.hist(cy_relative, bins=30, alpha=0.5, label='cy/height')
        plt.title('Normalized Principal Point Distribution')
        plt.xlabel('Normalized Coordinate')
        plt.ylabel('Count')
        plt.legend()
        plt.grid(True)
        
        # 5. 主点位置散点图
        plt.subplot(2, 3, 5)
        plt.scatter(orig_cx, orig_cy, alpha=0.5)
        
        # 添加平均图像尺寸的参考线
        avg_width = np.mean(widths)
        avg_height = np.mean(heights)
        plt.axvline(x=avg_width/2, color='r', linestyle='--', alpha=0.5)
        plt.axhline(y=avg_height/2, color='r', linestyle='--', alpha=0.5)
        
        plt.title('Principal Point Positions')
        plt.xlabel('cx (pixels)')
        plt.ylabel('cy (pixels)')
        plt.grid(True)
        
        # 6. 焦距与主点的关系
        plt.subplot(2, 3, 6)
        plt.scatter(orig_fx, orig_cx, alpha=0.5, label='fx vs cx')
        plt.scatter(orig_fy, orig_cy, alpha=0.5, label='fy vs cy')
        plt.title('Focal Length vs Principal Point')
        plt.xlabel('Focal Length (pixels)')
        plt.ylabel('Principal Point Coordinate (pixels)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Intrinsics distribution visualization saved to {output_path}")
        else:
            plt.show()
        
        plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Camera Intrinsics Estimator Inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model')
    parser.add_argument('--target_size', type=int, nargs=2, default=[224, 224],
                        metavar=('HEIGHT', 'WIDTH'),
                        help='Model target size (default: 224 224)')
    parser.add_argument('--padding', type=int, default=0,
                        help='Padding value (0-255, default: 0)')
    parser.add_argument('--image', type=str, 
                        help='Path to a single image')
    parser.add_argument('--dir', type=str, 
                        help='Path to a directory containing images')
    parser.add_argument('--output', type=str, default='predictions.csv',
                        help='Output CSV file path (default: predictions.csv)')
    parser.add_argument('--visualize_preprocess', action='store_true',
                        help='Visualize preprocessing steps')
    parser.add_argument('--visualize_intrinsics', action='store_true',
                        help='Visualize camera intrinsics distribution')
    
    args = parser.parse_args()
    
    # 确保目标尺寸是(height, width)
    target_size = tuple(args.target_size)
    if len(target_size) == 2:
        print(f"Target size set to: height={target_size[0]}, width={target_size[1]}")
    else:
        raise ValueError("Target size must have exactly two dimensions (height, width)")
    
    # 初始化推理器
    estimator = FocalEstimatorInference(
        args.model,
        target_size=target_size,
        padding_value=args.padding
    )
    
    print(f"Model loaded successfully. Input size: {estimator.target_size}")
    
    if args.image:
        # 处理单张图像
        print(f"Processing image: {args.image}")
        result = estimator.predict(args.image)
        
        print("\nPrediction Result:")
        print(f"Original Size: {result['original_size'][0]}x{result['original_size'][1]}")
        print(f"Scale Factor: {result['scale_factor']:.6f}")
        print(f"Padding Offset: (left={result['padding_offset'][0]}, top={result['padding_offset'][1]})")
        
        scaled = result["predicted_values_scaled"]
        original = result["predicted_values_original"]
        
        print("\nScaled Values:")
        print(f"  Focal: fx={scaled['fx']:.2f}, fy={scaled['fy']:.2f}")
        print(f"  Principal Point: cx={scaled['cx']:.2f}, cy={scaled['cy']:.2f}")
        
        print("\nOriginal Values:")
        print(f"  Focal: fx={original['fx']:.2f}, fy={original['fy']:.2f}")
        print(f"  Principal Point: cx={original['cx']:.2f}, cy={original['cy']:.2f}")
        
        # 可视化预处理（如果需要）
        if args.visualize_preprocess:
            estimator.visualize_preprocessing(args.image, "preprocessing_visualization.png")
    
    elif args.dir:
        # 处理整个目录
        print(f"Processing images in directory: {args.dir}")
        results = estimator.predict_directory(args.dir, args.output)
        
        # 可视化相机内参分布（如果需要）
        if args.visualize_intrinsics and results:
            estimator.visualize_intrinsics_distribution(results, "intrinsics_distribution.png")
    else:
        print("Please provide either --image or --dir argument.")