import os
import math
import torch
import numpy as np
import cv2
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms as transforms
import csv
import glob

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

        # 反解theta: r = f * (theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9)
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
        return src_x, src_y, mask, fish_f

    def fisheye_remap(self, image, pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
                      fov=np.pi, fisheye_size=None, model='equidistant', kb_params=None, square_output=False):
        """
        支持多种模型的鱼眼重映射
        square_output: 是否自动padding为1:1输出
        """
        h, w = image.shape[:2]
        if square_output:
            side = max(w, h)
            fisheye_w = fisheye_h = side
        else:
            fisheye_w, fisheye_h = fisheye_size if fisheye_size else (w, h)
        map_x, map_y, mask, fish_f = self.generate_fisheye_map(
            pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
            fisheye_w, fisheye_h, fov=fov, model=model, kb_params=kb_params
        )
        fisheye_img = cv2.remap(
            image, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        fisheye_img[~mask] = [0, 0, 0]
        return fisheye_img, fish_f

    def undistort_fisheye_to_pinhole(self,fisheye_img, 
                                     fish_f, fish_cx, fish_cy, 
                                     pinhole_fx, pinhole_fy, pinhole_cx, pinhole_cy,
                                     fov=np.pi, 
                                     model='kb', 
                                     kb_params=None, 
                                     output_size=None):
        h_fish, w_fish = fisheye_img.shape[:2]
        if output_size is None:
            w_out, h_out = w_fish, h_fish
        else:
            w_out, h_out = output_size

        jj, ii = np.meshgrid(np.arange(w_out), np.arange(h_out))
        x_norm = (jj - pinhole_cx) / pinhole_fx
        y_norm = (ii - pinhole_cy) / pinhole_fy
        theta = np.arctan(np.sqrt(x_norm**2 + y_norm**2))
        phi = np.arctan2(y_norm, x_norm)
        theta_max = fov / 2

        if model == 'equidistant':
            r = fish_f * theta
        elif model == 'equisolid':
            r = 2 * fish_f * np.sin(theta / 2)
        elif model == 'orthographic':
            r = fish_f * np.sin(theta)
        elif model == 'stereographic':
            r = 2 * fish_f * np.tan(theta / 2)
        elif model == 'kb':
            if kb_params is None:
                kb_params = dict(k1=1.0, k2=0.0, k3=0.0, k4=0.0)
            k1 = kb_params.get('k1', 1.0)
            k2 = kb_params.get('k2', 0.0)
            k3 = kb_params.get('k3', 0.0)
            k4 = kb_params.get('k4', 0.0)
            r = fish_f * (k1*theta + k2*theta**3 + k3*theta**5 + k4*theta**7)
        else:
            raise ValueError(f"Unknown model: {model}")

        mask = theta <= theta_max
        x_fish = fish_cx + r * np.cos(phi)
        y_fish = fish_cy + r * np.sin(phi)
        x_fish[~mask] = 0
        y_fish[~mask] = 0

        undistorted_img = cv2.remap(
            fisheye_img, 
            x_fish.astype(np.float32), 
            y_fish.astype(np.float32), 
            interpolation=cv2.INTER_CUBIC, 
            borderMode=cv2.BORDER_CONSTANT, 
            borderValue=(0, 0, 0)
        )
        undistorted_img[~mask] = [0, 0, 0]
        return undistorted_img

    def undistort_fisheye_opencv(self,fisheye_img, fish_f, fish_cx, fish_cy, kb_params, output_size=None):
        """
        用OpenCV的fisheye模型将鱼眼图像反畸变为针孔图像
        kb_params: dict, 包含k1~k4
        """
        h, w = fisheye_img.shape[:2]
        if output_size is None:
            output_size = (w, h)
        K = np.array([[fish_f, 0, fish_cx],
                      [0, fish_f, fish_cy],
                      [0,      0,      1]], dtype=np.float64)
        D = np.array([
            kb_params.get('k1', 0.0),
            kb_params.get('k2', 0.0),
            kb_params.get('k3', 0.0),
            kb_params.get('k4', 0.0)
        ], dtype=np.float64)
        new_K = K.copy()
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, output_size, cv2.CV_16SC2)
        undistorted = cv2.remap(fisheye_img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return undistorted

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
        from model.focal_estimator import FocalEstimator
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
        img = Image.open(image_path).convert('RGB')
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
# def safe_kb_params(fov):
#     theta_max = fov / 2
#     for _ in range(100):  # 最多尝试100次
#         k1 = np.random.uniform(0.9, 1.2)
#         k2 = np.random.uniform(-0.2, -0.08)
#         k3 = np.random.uniform(0.01, 0.08)
#         k4 = np.random.uniform(-0.04, 0.002)
#         k5 = np.random.uniform(0.0, 1e-4)
#         def kb_deriv(theta):
#             return 3*k1*theta**2 + 5*k2*theta**4 + 7*k3*theta**6 + 9*k4*theta**8
#         thetas = np.linspace(0, theta_max, 20)
#         if np.all(kb_deriv(thetas) > 0):
#             return dict(k1=k1, k2=k2, k3=k3, k4=k4)
#     # fallback
#     return dict(k1=1.0, k2=0.0, k3=0.0, k4=0.0)
def main(model_path, image_path, output_fisheye_path=None, fov_degree=180, square_output=False, csv_path="intrinsics.csv"):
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
    k1 = np.random.uniform(0.9, 1.2)
    k2 = np.random.uniform(-0.2, -0.08)
    k3 = np.random.uniform(0.01, 0.08)
    k4 = np.random.uniform(-0.04, 0.002)
    kb_params = dict(k1=k1, k2=k2, k3=k3, k4=k4)
    print(kb_params)
    fisheye_img, fish_f = dataTrans.fisheye_remap(
        img, fx, fy, cx, cy, fov=fov, model='kb', kb_params=kb_params, square_output=square_output
    )
    # 保存内参和图像名到CSV
    csv_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not csv_exists:
            writer.writerow(["image", "fx", "fy", "cx", "cy", "fish_f"])
        writer.writerow([os.path.basename(image_path), fx, fy, cx, cy, fish_f])

    if output_fisheye_path:
        cv2.imwrite(output_fisheye_path, fisheye_img)
        print(f"Fisheye image saved to {output_fisheye_path}")
    else:
        cv2.imshow("Fisheye", fisheye_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def batch_convert_folder(model_path, input_folder, output_folder, fov_degree=180, square_output=False, csv_path="intrinsics.csv"):
    os.makedirs(output_folder, exist_ok=True)
    image_paths = sorted(glob.glob(os.path.join(input_folder, "*.*")))
    image_paths = [p for p in image_paths if p.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))]
    estimator = FocalEstimatorInference(model_path)
    dataTrans = DataTransformation()
    fov = math.radians(fov_degree)
    csv_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not csv_exists:
            writer.writerow(["image", "fx", "fy", "cx", "cy", "fish_f", "k1", "k2", "k3", "k4", "k5"])
        for img_path in image_paths:
            result = estimator.predict(img_path)
            pinhole_params = result["predicted_values_original"]
            fx, fy, cx, cy = pinhole_params["fx"], pinhole_params["fy"], pinhole_params["cx"], pinhole_params["cy"]
            img = cv2.imread(img_path)
            kb_params = safe_kb_params(fov)
            k1 = kb_params.get('k1', 1.0)
            k2 = kb_params.get('k2', 0.0)
            k3 = kb_params.get('k3', 0.0)
            k4 = kb_params.get('k4', 0.0)
            k5 = kb_params.get('k5', 0.0)
            fisheye_img, fish_f = dataTrans.fisheye_remap(
                img, fx, fy, cx, cy, fov=fov, model='kb', kb_params=kb_params, square_output=square_output
            )
            writer.writerow([os.path.basename(img_path), fx, fy, cx, cy, fish_f, k1, k2, k3, k4, k5])
            out_path = os.path.join(output_folder, os.path.basename(img_path))
            cv2.imwrite(out_path, fisheye_img)
            print(f"Saved: {out_path}")

def safe_kb_params(fov):
    theta_max = fov / 2
    for _ in range(100):
        k1 = np.random.uniform(0.9, 1.2)
        k2 = np.random.uniform(-0.2, -0.08)
        k3 = np.random.uniform(0.01, 0.08)
        k4 = np.random.uniform(-0.04, 0.002)
        k5 = np.random.uniform(0.0, 1e-4)
        def kb_deriv(theta):
            return k1 + 3*k2*theta**2 + 5*k3*theta**4 + 7*k4*theta**6
        thetas = np.linspace(0, theta_max, 20)
        if np.all(kb_deriv(thetas) > 0):
            return dict(k1=k1, k2=k2, k3=k3, k4=k4, k5=k5)
    return dict(k1=1.0, k2=0.0, k3=0.0, k4=0.0)
def generate_grid_image(width=512, height=512, grid_size=32, color=(0, 255, 0), bg_color=(0, 0, 0)):
    """生成网格图像"""
    img = np.full((height, width, 3), bg_color, dtype=np.uint8)
    for x in range(0, width, grid_size):
        cv2.line(img, (x, 0), (x, height-1), color, 1)
    for y in range(0, height, grid_size):
        cv2.line(img, (0, y), (width-1, y), color, 1)
    return img

if __name__ == "__main__":
    # # 1. 生成针孔网格图像
    # grid_img = generate_grid_image(width=512, height=512, grid_size=32)
    # cv2.imwrite("grid.png", grid_img)
    # print("Grid image saved as grid.png")
    # fx = fy = 256
    # cx = cy = 256
    # fov = math.radians(180)
    # dataTrans = DataTransformation()

    # # 畸变极小（近似针孔，k1=1, 其余为0）
    # kb_params_none = dict(k1=1.0, k2=0.0, k3=0.0, k4=0.0)
    # fisheye_none = dataTrans.fisheye_remap(
    #     grid_img, fx, fy, cx, cy, fov=fov, model='kb', kb_params=kb_params_none, square_output=True
    # )
    # cv2.imwrite("grid_fisheye_none.png", fisheye_none)
    # print("Fisheye (no distortion) saved as grid_fisheye_none.png")

    # # 畸变极大（k1=1, k2=0.1, k3=0.05, k4=0.01，实际可根据需要调整更大）
    # kb_params_strong = dict(k1=1.0, k2=0.15, k3=0.08, k4=0.02)
    # fisheye_strong = dataTrans.fisheye_remap(
    #     grid_img, fx, fy, cx, cy, fov=fov, model='kb', kb_params=kb_params_strong, square_output=True
    # )
    # cv2.imwrite("grid_fisheye_strong.png", fisheye_strong)
    # print("Fisheye (strong distortion) saved as grid_fisheye_strong.png")

    # # 可视化对比
    # cv2.imshow("Pinhole Grid", grid_img)
    # cv2.imshow("Fisheye None", fisheye_none)
    # cv2.imshow("Fisheye Strong", fisheye_strong)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    import argparse
    parser = argparse.ArgumentParser(description="Focal length prediction + fisheye transformation")
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--output', type=str, default='fisheye_result.jpg', help='Output fisheye image path')
    parser.add_argument('--fov', type=int, default=180, help='FOV of fisheye image (degree), e.g., 180, 210')
    parser.add_argument('--square', action='store_true', help='Output 1:1 square image with padding')
    parser.add_argument('--input_dir', type=str, help='Input folder for batch conversion')
    parser.add_argument('--output_dir', type=str, help='Output folder for batch conversion')
    args = parser.parse_args()
    if args.input_dir and args.output_dir:
        batch_convert_folder(args.model, args.input_dir, args.output_dir, args.fov, args.square)
    else:
        main(args.model, args.image, args.output, args.fov, square_output=args.square)