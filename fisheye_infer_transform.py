import os
import math
import torch
import numpy as np
import cv2
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms as transforms


# ------------------ DataTransformation 类（鱼眼映射/投影） ------------------

class DataTransformation:
    def __init__(self):
        self.degree = 4

    def equidistant_backward_map(self, x, y, fish_f, fish_cx, fish_cy, 
                                pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy, 
                                fov=np.pi):
        """
        等距投影的反向映射（鱼眼→针孔），严格遵循理论推导
        参数:
            x, y: 鱼眼图像像素坐标（目标坐标）
            fish_f: 鱼眼相机焦距（像素单位，控制极径缩放）
            fish_cx, fish_cy: 鱼眼图像主点（中心）
            pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy: 针孔相机内参
            fov: 鱼眼视场角（弧度），θ_max = fov/2
        返回:
            src_x, src_y: 针孔图像中对应的采样坐标（源坐标）
            mask: 有效视场掩码（True表示在视场内）
        """
        # 1. 鱼眼坐标→以主点为中心的极坐标
        dx = x - fish_cx  # 鱼眼图像中x方向偏离主点的距离
        dy = y - fish_cy  # 鱼眼图像中y方向偏离主点的距离
        r = np.sqrt(dx**2 + dy**2)  # 极径（鱼眼图像中到中心的距离）
        phi = np.arctan2(dy, dx)    # 方位角（与x轴夹角）

        # 2. 计算极角θ，并过滤超出视场的像素
        theta_max = fov / 2  # 最大极角（视场角的一半）
        theta = r / fish_f   # 等距投影核心：θ = r / f_fish（因r = f_fish·θ）
        mask = theta <= theta_max  # 仅保留视场内的像素

        # 3. 极角θ→针孔图像的归一化坐标（x, y）
        # 针孔相机归一化坐标：x = tanθ·cosφ，y = tanθ·sinφ
        tan_theta = np.tan(theta)
        norm_x = tan_theta * np.cos(phi)
        norm_y = tan_theta * np.sin(phi)

        # 4. 归一化坐标→针孔图像像素坐标
        src_x = pinhole_fx * norm_x + pinhole_cx
        src_y = pinhole_fy * norm_y + pinhole_cy

        # 对视场外的像素设置无效值（如0）
        src_x[~mask] = 0
        src_y[~mask] = 0
        return src_x, src_y, mask

    def equisolid_backward_map(self, x, y, fish_f, fish_cx, fish_cy, 
                              pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy, 
                              fov=np.pi):
        """
        等立体角投影的反向映射（鱼眼→针孔）
        """
        dx = x - fish_cx
        dy = y - fish_cy
        r = np.sqrt(dx**2 + dy**2)
        phi = np.arctan2(dy, dx)
        theta_max = fov / 2
        # 等立体角模型：r = 2 * f * sin(theta/2) => theta = 2 * arcsin(r/(2f))
        theta = 2 * np.arcsin(np.clip(r / (2 * fish_f), 0, 1))
        mask = theta <= theta_max
        tan_theta = np.tan(theta)
        norm_x = tan_theta * np.cos(phi)
        norm_y = tan_theta * np.sin(phi)
        src_x = pinhole_fx * norm_x + pinhole_cx
        src_y = pinhole_fy * norm_y + pinhole_cy
        src_x[~mask] = 0
        src_y[~mask] = 0
        return src_x, src_y, mask

    def orthographic_backward_map(self, x, y, fish_f, fish_cx, fish_cy, 
                                 pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy, 
                                 fov=np.pi):
        """
        正交投影的反向映射（鱼眼→针孔）
        """
        dx = x - fish_cx
        dy = y - fish_cy
        r = np.sqrt(dx**2 + dy**2)
        phi = np.arctan2(dy, dx)
        theta_max = fov / 2
        # 正交模型：r = f * sin(theta) => theta = arcsin(r/f)
        theta = np.arcsin(np.clip(r / fish_f, 0, 1))
        mask = theta <= theta_max
        tan_theta = np.tan(theta)
        norm_x = tan_theta * np.cos(phi)
        norm_y = tan_theta * np.sin(phi)
        src_x = pinhole_fx * norm_x + pinhole_cx
        src_y = pinhole_fy * norm_y + pinhole_cy
        src_x[~mask] = 0
        src_y[~mask] = 0
        return src_x, src_y, mask

    def stereographic_backward_map(self, x, y, fish_f, fish_cx, fish_cy, 
                                  pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy, 
                                  fov=np.pi):
        """
        等面积（立体）投影的反向映射（鱼眼→针孔）
        """
        dx = x - fish_cx
        dy = y - fish_cy
        r = np.sqrt(dx**2 + dy**2)
        phi = np.arctan2(dy, dx)
        theta_max = fov / 2
        # 立体模型：r = 2 * f * tan(theta/2) => theta = 2 * arctan(r/(2f))
        theta = 2 * np.arctan(r / (2 * fish_f))
        mask = theta <= theta_max
        tan_theta = np.tan(theta)
        norm_x = tan_theta * np.cos(phi)
        norm_y = tan_theta * np.sin(phi)
        src_x = pinhole_fx * norm_x + pinhole_cx
        src_y = pinhole_fy * norm_y + pinhole_cy
        src_x[~mask] = 0
        src_y[~mask] = 0
        return src_x, src_y, mask

    def kb_backward_map(self, x, y, fish_f, fish_cx, fish_cy,
                       pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
                       k1=1.0, k2=0.0, k3=0.0, k4=0.0, fov=np.pi, max_iter=10):
        """
        KB多项式投影的反向映射（鱼眼→针孔）
        参数:
            x, y: 鱼眼图像像素坐标（目标坐标）
            fish_f: 鱼眼相机焦距
            fish_cx, fish_cy: 鱼眼主点
            pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy: 针孔内参
            k1~k4: KB多项式系数
            fov: 视场角（弧度）
            max_iter: 牛顿迭代次数
        返回:
            src_x, src_y: 针孔图像采样坐标
            mask: 有效视场掩码
        """
        dx = x - fish_cx
        dy = y - fish_cy
        r = np.sqrt(dx**2 + dy**2)
        phi = np.arctan2(dy, dx)
        theta_max = fov / 2

        # 反解theta: r = f * (k1*theta + k2*theta^3 + k3*theta^5 + k4*theta^7)
        # 初值
        theta = r / (fish_f * k1 + 1e-8)
        theta = np.clip(theta, 0, theta_max)
        for _ in range(max_iter):
            poly = k1*theta + k2*theta**3 + k3*theta**5 + k4*theta**7
            dpoly = k1 + 3*k2*theta**2 + 5*k3*theta**4 + 7*k4*theta**6
            f_theta = fish_f * poly - r
            f_prime = fish_f * dpoly
            theta = theta - f_theta / (f_prime + 1e-8)
            theta = np.clip(theta, 0, theta_max)
        mask = (theta <= theta_max) & (r <= fish_f * (k1*theta_max + k2*theta_max**3 + k3*theta_max**5 + k4*theta_max**7))

        tan_theta = np.tan(theta)
        norm_x = tan_theta * np.cos(phi)
        norm_y = tan_theta * np.sin(phi)
        src_x = pinhole_fx * norm_x + pinhole_cx
        src_y = pinhole_fy * norm_y + pinhole_cy
        src_x[~mask] = 0
        src_y[~mask] = 0
        return src_x, src_y, mask

    def generate_fisheye_map(self, pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
                             fisheye_width, fisheye_height, fov=np.pi, model='equidistant', kb_params=None):
        """
        生成鱼眼图像到针孔图像的映射表，支持多种模型
        model: 'equidistant' | 'equisolid' | 'orthographic' | 'stereographic' | 'kb'
        kb_params: dict, 仅在model='kb'时有效，包含k1,k2,k3,k4
        """
        fish_cx = fisheye_width // 2
        fish_cy = fisheye_height // 2
        r_max = np.sqrt(fish_cx**2 + fish_cy**2)
        theta_max = fov / 2
        if model == 'equidistant':
            fish_f = r_max / theta_max
            map_func = self.equidistant_backward_map
            map_args = {}
        elif model == 'equisolid':
            fish_f = r_max / (2 * np.sin(theta_max / 2))
            map_func = self.equisolid_backward_map
            map_args = {}
        elif model == 'orthographic':
            fish_f = r_max / np.sin(theta_max)
            map_func = self.orthographic_backward_map
            map_args = {}
        elif model == 'stereographic':
            fish_f = r_max / (2 * np.tan(theta_max / 2))
            map_func = self.stereographic_backward_map
            map_args = {}
        elif model == 'kb':
            # KB模型 fish_f 通常与k1配合，r_max = fish_f * (k1*theta_max + k2*theta_max^3 + ...)
            if kb_params is None:
                kb_params = dict(k1=1.0, k2=0.0, k3=0.0, k4=0.0)
            k1 = kb_params.get('k1', 1.0)
            k2 = kb_params.get('k2', 0.0)
            k3 = kb_params.get('k3', 0.0)
            k4 = kb_params.get('k4', 0.0)
            # k1必须为正且远大于其他项，否则畸变不明显
            denom = k1*theta_max + k2*theta_max**3 + k3*theta_max**5 + k4*theta_max**7
            fish_f = r_max / (denom + 1e-8)
            map_func = self.kb_backward_map
            map_args = dict(k1=k1, k2=k2, k3=k3, k4=k4)
        else:
            raise ValueError(f"Unknown fisheye model: {model}")

        x = np.arange(fisheye_width, dtype=np.float32)
        y = np.arange(fisheye_height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        src_x, src_y, mask = map_func(
            xx, yy, fish_f, fish_cx, fish_cy,
            pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
            fov=fov, **map_args
        )
        return src_x, src_y, mask

    def fisheye_remap(self, image, pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
                      fov=np.pi, fisheye_size=None, model='equidistant', kb_params=None):
        """
        支持多种模型的鱼眼重映射
        model: 'equidistant' | 'equisolid' | 'orthographic' | 'stereographic' | 'kb'
        kb_params: dict, 仅在model='kb'时有效
        """
        h, w = image.shape[:2]
        fisheye_w, fisheye_h = fisheye_size if fisheye_size else (w, h)
        map_x, map_y, mask = self.generate_fisheye_map(
            pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
            fisheye_w, fisheye_h, fov=fov, model=model, kb_params=kb_params
        )
        import cv2
        fisheye_img = cv2.remap(
            image, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        fisheye_img[~mask] = [0, 0, 0]
        return fisheye_img

# ------------------ 其他类保持不变（FocalEstimatorInference 等） ------------------

class FocalEstimatorInference:
    # （代码与原版本一致，此处省略，保持模型加载和内参预测逻辑不变）
    def __init__(self, model_path, target_size=(224, 224), padding_value=0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.target_size = target_size
        self.padding_value = padding_value
        self.base_transform = transforms.Compose([transforms.ToTensor()])
        self.output_dim = self._detect_output_dim()

    def _load_model(self, model_path):
        import sys
        sys.path.append(os.path.dirname('.'))
        from focal_length_estimate.model.focal_estimator import FocalEstimator
        model = FocalEstimator()
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        if list(state_dict.keys())[0].startswith('module.'):
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]
                new_state_dict[name] = v
            state_dict = new_state_dict
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device)
        model.eval()
        return model

    def _detect_output_dim(self):
        dummy_input = torch.randn(1, 3, *self.target_size[::-1]).to(self.device)
        with torch.no_grad():
            output = self.model(dummy_input)
        return output.shape[1]

    def preprocess_image(self, image_path):
        # if image_path.endswith('.jpg') or image_path.endswith('.png'):
        try:
            img = Image.open(image_path).convert('RGB')
        except:
            # 读取二进制文件为numpy数组，然后转为PIL Image
            import pickle
            with open(image_path, 'rb') as f:
                arr = pickle.load(f)
            img = Image.fromarray(arr)
        original_width, original_height = img.size
        target_height, target_width = self.target_size
        width_ratio = target_width / original_width
        height_ratio = target_height / original_height
        scale = min(width_ratio, height_ratio)
        scaled_width = int(original_width * scale)
        scaled_height = int(original_height * scale)
        img = img.resize((scaled_width, scaled_height), Image.LANCZOS)
        padded_img = Image.new('RGB', (target_width, target_height), (self.padding_value,)*3)
        pad_left = (target_width - scaled_width) // 2
        pad_top = (target_height - scaled_height) // 2
        padded_img.paste(img, (pad_left, pad_top))
        img_tensor = self.base_transform(padded_img)
        return {
            "tensor": img_tensor,
            "original_size": (original_width, original_height),
            "scaled_size": (scaled_width, scaled_height),
            "scale_factor": scale,
            "padding_offset": (pad_left, pad_top)
        }

    def predict(self, image_path):
        preprocessed = self.preprocess_image(image_path)
        input_tensor = preprocessed["tensor"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
        pred_values = output.squeeze().cpu().numpy()
        scale = preprocessed["scale_factor"]
        pad_left, pad_top = preprocessed["padding_offset"]
        if self.output_dim == 4:
            pred_fx_scaled, pred_fy_scaled, pred_cx_scaled, pred_cy_scaled = pred_values
        else:
            pred_fx_scaled, pred_fy_scaled = pred_values[:2]
            pred_cx_scaled, pred_cy_scaled = preprocessed["scaled_size"][0]//2, preprocessed["scaled_size"][1]//2
        pred_fx_original = pred_fx_scaled / scale
        pred_fy_original = pred_fy_scaled / scale
        pred_cx_original = (pred_cx_scaled - pad_left) / scale
        pred_cy_original = (pred_cy_scaled - pad_top) / scale
        pred_cx_original = max(0, min(pred_cx_original, preprocessed["original_size"][0]-1))
        pred_cy_original = max(0, min(pred_cy_original, preprocessed["original_size"][1]-1))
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

# ------------------ 主流程保持不变 ------------------

def main(model_path, image_path, output_fisheye_path=None, fov_degree=180):
    # 1. 预测针孔相机内参
    estimator = FocalEstimatorInference(model_path)
    result = estimator.predict(image_path)
    pinhole_params = result["predicted_values_original"]
    fx, fy, cx, cy = pinhole_params["fx"], pinhole_params["fy"], pinhole_params["cx"], pinhole_params["cy"]
    print(f"Predicted pinhole params: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")

    # 2. 转换为鱼眼图像（视场角转换为弧度）
    img = cv2.imread(image_path)
    fov = math.radians(fov_degree)  # 视场角（度→弧度）
    dataTrans = DataTransformation()
    # fisheye_img = dataTrans.fisheye_remap(img, fx, fy, cx, cy, fov=fov, model='orthographic')
    # k1 = -0.20278933896605422
    # k2 = 0.08288339931995303
    # k3 = -0.06689834182401695
    # k4 = 0.023465066104937603
    k1 = np.random.uniform(-0.2, -0.08)
    k2 = np.random.uniform(0.01, 0.08)
    k3 = np.random.uniform(-0.04, 0.002)
    k4 = np.random.uniform(0.0, 1e-4)
    kb_params = dict(k1=k1, k2=k2, k3=k3, k4=k4)  # 你可以根据标定结果设置
    fisheye_img = dataTrans.fisheye_remap(
        img, fx, fy, cx, cy, fov=fov, model='kb', kb_params=kb_params
    )
    
    if output_fisheye_path:
        cv2.imwrite(output_fisheye_path, fisheye_img)
        print(f"Fisheye image saved to {output_fisheye_path}")
    else:
        cv2.imshow("Fisheye", fisheye_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Focal length prediction + fisheye transformation")
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output', type=str, default='fisheye_result.jpg', help='Output fisheye image path')
    parser.add_argument('--fov', type=int, default=180, help='FOV of fisheye image (degree), e.g., 180, 210')
    args = parser.parse_args()
    main(args.model, args.image, args.output, args.fov)
