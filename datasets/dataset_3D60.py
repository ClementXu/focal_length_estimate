###################################
# 360 dataset pytorch dataloader
###################################
import os,sys
import numpy as np
import cv2
import PIL.Image as Image
import datetime
import imageio
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from scipy.spatial.transform import Rotation as R
import torch.nn.functional as F
import math
# 获取当前脚本的绝对路径的上级目录（即 project/ 目录）
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)  # 将上级目录添加到 sys.path
import supervision as L
import spherical as S360
# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

############################################################################################################
# We use a text file to hold our dataset's filenames
# The "filenames list" has the following format 
#
# path/to/Left/rgb.png path/to/Right/rgb.png path/to/Up/rgb.png path/to/Left/depth.exr path/to/Right/depth.exr path/to/Up/depth.exr 
#
# We also have a Trinocular version, but you get the feeling.
#############################################################################################################

class Dataset3D60(Dataset):
    #360D Dataset#
    def __init__(self, filenamesFile, delimiter, mode, inputShape, transform=None, rescaled=False):
        #########################################################################################################
        # Arguments:
        # -filenamesFile: Absolute path to the aforementioned filenames .txt file
        # -transform    : (Optional) transform to be applied on a sample
        # -mode         : Dataset mode. Available options: mono, lr (Left-Right), ud (Up-Down), tc (Trinocular)
        #########################################################################################################
        self.height = inputShape[0]
        self.width = inputShape[1]
        self.sample = {}                                # one dataset sample (dictionary)
        self.resize2 = transforms.Resize([128, 256])    # function to resize input image by a factor of 2
        self.resize4 = transforms.Resize([64, 128])     # function to resize input image by a factor of 4
        self.pilToTensor =  transforms.ToTensor() if transform is None else transforms.Compose((
        [
            transforms.ToTensor(),                      # function to convert pillow image to tensor
            transform        
        ])
        )
        self.filenamesFilePath = filenamesFile          # file containing image paths to load
        self.delimiter = delimiter                      # delimiter in filenames file        
        self.mode = mode                                # dataset mode
        self.initDict()                        # initializes dictionary with filepaths
        self.loadFilenamesFile()                        # loads filepaths to dictionary
        self.rescaled = rescaled
        self.normalize = False
    # Check if given dataset mode is correct
    # Available modes: mono, lr, ud, tc
    def checkMode(self, mode):
        accepted = False
        if (mode != "mono" and mode != "lr" and mode != "ud" and mode != "tc"):
            print("{} | Given dataset mode [{}] is not known. Available modes: mono, lr, ud, tc".format(datetime.datetime.now(), mode))
            exit()
        else:
            accepted = True
        return accepted

    def initDict(self):
        keys = ["leftRGB", "rightRGB", "upRGB", "leftDepth", "rightDepth", "upDepth"]
        scales = ["", "2", "4"]
        for k in keys:
            for s in scales:
                self.sample[f"{k}{s}"] = []

    # configures dataset samples when in Trinocular mode
    def initMode(self, lines):
        for line in lines:
            leftRGBPath = line.split(self.delimiter)[0]
            rightRGBPath = line.split(self.delimiter)[1]
            upRGBPath = line.split(self.delimiter)[2]
            leftDepthPath = line.split(self.delimiter)[3]
            rightDepthPath = line.split(self.delimiter)[4]
            upDepthPath = line.split(self.delimiter)[5]
            self.sample["leftRGB"].append(leftRGBPath)
            self.sample["rightRGB"].append(rightRGBPath)
            self.sample["upRGB"].append(upRGBPath)
            self.sample["leftDepth"].append(leftDepthPath)
            self.sample["rightDepth"].append(rightDepthPath)
            self.sample["upDepth"].append(upDepthPath)

    # Loads filenames from .txt file and saves the samples' paths w.r.t. the dataset mode
    # def loadFilenamesFile(self):
    #     if (not os.path.exists(self.filenamesFilePath)):
    #         print("{} | Filepath [{}] does not exist.".format(datetime.datetime.now(), self.filenamesFilePath))
    #         exit()
    #     fileID = open(self.filenamesFilePath, "r")
    #     lines = fileID.readlines()
    #     if (lines == 0):
    #         print("{} | Cannot open file: {}".format(datetime.datetime.now(), self.filenamesFilePath))
    #         exit()
    #     self.length = len(lines)
    #     self.initMode(lines)
    def loadFilenamesFile(self):
        with open(self.filenamesFilePath, 'r') as f:
            lines = [line.strip().split(self.delimiter) for line in f]
        self.length = len(lines)
        for line in lines:
            for i, k in enumerate(["leftRGB", "rightRGB", "upRGB", "leftDepth", "rightDepth", "upDepth"]):
                self.sample[k].append(line[i])
 
    def __len__(self):
        return self.length

    def _load_image(self, path):
        img = Image.open(path)
        return np.array(img)[..., :3]

    # def _load_depth(self, path):
    #     print(f"文件存在: {os.path.exists(path)}")
    #     print(f"文件大小: {os.path.getsize(path)} 字节")        
    #     depth = imageio.imread(path, format='EXR-FI')
    #     return depth[..., 0] if depth.ndim == 3 else depth.squeeze()
    def _load_depth(self, path):
        # 初始打印文件信息
        print(f"Loading depth file: {path}")
        print(f"文件存在: {os.path.exists(path)}")
        
        # 检查文件是否为空
        file_size = os.path.getsize(path)
        print(f"文件大小: {file_size} 字节")
        
        if not os.path.exists(path) or file_size == 0:
            warnings.warn(f"⚠️ 无效的深度图文件: {path} - 文件不存在或为空")
            return np.zeros((512, 512), dtype=np.float32)  # 返回空白深度图
        
        try:
            # 尝试使用imageio加载EXR
            try:
                print("尝试使用imageio加载EXR...")
                depth = imageio.imread(path, format='EXR-FI')
                depth = depth[..., 0] if depth.ndim == 3 else depth.squeeze()
                print("✅ imageio加载成功")
                return depth
            except Exception as imageio_err:
                print(f"imageio加载失败: {imageio_err}")
                
            # 尝试使用pyexr库
            try:
                import pyexr
                print("尝试使用pyexr加载...")
                depth = pyexr.open(path).get()
                depth = depth[..., 0] if depth.ndim == 3 else depth.squeeze()
                print("✅ pyexr加载成功")
                return depth
            except ImportError:
                print("pyexr未安装，跳过此方法")
            except Exception as pyexr_err:
                print(f"pyexr加载失败: {pyexr_err}")
                
            # 尝试使用OpenEXR原生库
            try:
                import OpenEXR
                import Imath
                print("尝试使用OpenEXR原生库加载...")
                
                exr_file = OpenEXR.InputFile(path)
                dw = exr_file.header()['dataWindow']
                width = dw.max.x - dw.min.x + 1
                height = dw.max.y - dw.min.y + 1
                
                # 深度图通常在R通道
                channel_data = exr_file.channel('R', Imath.PixelType(Imath.PixelType.FLOAT))
                depth = np.frombuffer(channel_data, dtype=np.float32)
                depth.shape = (height, width)
                
                print("✅ OpenEXR原生库加载成功")
                return depth
            except ImportError:
                print("OpenEXR未安装，跳过此方法")
            except Exception as exr_err:
                print(f"OpenEXR原生库加载失败: {exr_err}")
                
            # 作为最后手段，尝试读取为普通图像
            try:
                print("尝试使用PIL加载为普通图像...")
                with Image.open(path) as img:
                    depth = np.array(img)
                    
                    # 处理16位深度图
                    if depth.dtype == np.uint16:
                        depth = depth.astype(np.float32) / 65535.0 * 100.0
                    
                    # 处理8位深度图
                    elif depth.dtype == np.uint8:
                        depth = depth.astype(np.float32) / 255.0 * 100.0
                    
                    depth = depth[..., 0] if depth.ndim == 3 else depth.squeeze()
                    print("⚠️ 警告：PIL加载成功，但结果可能不准确")
                    return depth
            except Exception as pil_err:
                print(f"PIL加载失败: {pil_err}")
                
            # 所有方法都失败
            raise RuntimeError(f"无法加载深度图: {path} - 所有方法均失败")
        
        except Exception as e:
            # 收集文件信息作为调试辅助
            file_info = {
                'path': path,
                'exists': os.path.exists(path),
                'size': os.path.getsize(path) if os.path.exists(path) else 0,
                'extension': os.path.splitext(path)[1].lower(),
            }
            
            error_message = (
                f"深度图加载失败\n"
                f"路径: {file_info['path']}\n"
                f"存在: {file_info['exists']}\n"
                f"大小: {file_info['size']}字节\n"
                f"类型: {file_info['extension']}\n"
                f"错误: {str(e)}"
            )
            
            warnings.warn(error_message)
            
            # 创建空白深度图作为替代
            return np.zeros((512, 512), dtype=np.float32)                   
    def loadItem(self, idx):
        item = {}
        if idx >= self.length:
            print(f"Index [{idx}] out of range. Dataset length: {self.length}")
            return item

        try:
            # 加载原始图像并保持 numpy 格式
            def load_image(path):
                img = Image.open(path)
                return np.array(img)[..., :3]  # 确保 RGB 三通道

            # 加载 RGB 图像
            left_rgb = load_image(self.sample["leftRGB"][idx])          # [H,W,3] uint8
            right_rgb = load_image(self.sample["rightRGB"][idx])        # [H,W,3] uint8
            up_rgb = load_image(self.sample["upRGB"][idx])              # [H,W,3] uint8

            # 加载深度图 (保持 numpy 格式)
            def load_depth(path):
                depth = imageio.imread(path, format="EXR-FI")
                if depth.ndim == 3:
                    return depth[..., 0].astype(np.float32)  # 提取第一通道
                return depth.squeeze().astype(np.float32)

            # 加载深度数据
            left_depth = load_depth(self.sample["leftDepth"][idx])      # [H,W] float32
            right_depth = load_depth(self.sample["rightDepth"][idx])     # [H,W] float32
            up_depth = load_depth(self.sample["upDepth"][idx])          # [H,W] float32

            # 多尺度处理
            if self.rescaled:
                # 图像缩放函数
                def resize_img(img, size):
                    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                
                # 深度缩放函数
                def resize_depth(depth, size):
                    return cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)

                # 计算缩放尺寸
                h, w = left_rgb.shape[:2]
                size_h2, size_w2 = h//2, w//2
                size_h4, size_w4 = h//4, w//4

                # 生成缩放后的图像
                left_rgb2 = resize_img(left_rgb, (size_w2, size_h2))     # [H/2,W/2,3]
                left_rgb4 = resize_img(left_rgb, (size_w4, size_h4))    # [H/4,W/4,3]
                right_rgb2 = resize_img(right_rgb, (size_w2, size_h2))   # [H/2,W/2,3]
                right_rgb4 = resize_img(right_rgb, (size_w4, size_h4))  # [H/4,W/4,3]
                up_rgb2 = resize_img(up_rgb, (size_w2, size_h2))        # [H/2,W/2,3]
                up_rgb4 = resize_img(up_rgb, (size_w4, size_h4))        # [H/4,W/4,3]

                # 生成缩放后的深度
                left_depth2 = resize_depth(left_depth, (size_w2, size_h2))  # [H/2,W/2]
                left_depth4 = resize_depth(left_depth, (size_w4, size_h4)) # [H/4,W/4]
                right_depth2 = resize_depth(right_depth, (size_w2, size_h2))
                right_depth4 = resize_depth(right_depth, (size_w4, size_h4))
                up_depth2 = resize_depth(up_depth, (size_w2, size_h2))
                up_depth4 = resize_depth(up_depth, (size_w4, size_h4))

            # 构建返回字典
            item = {
                # 原始尺度数据
                "leftRGB": left_rgb,            # [H,W,3] uint8
                "rightRGB": right_rgb,          # [H,W,3] uint8
                "upRGB": up_rgb,                # [H,W,3] uint8
                "leftDepth": left_depth,        # [H,W] float32
                "rightDepth": right_depth,      # [H,W] float32
                "upDepth": up_depth,            # [H,W] float32
                "depthFilename": os.path.basename(self.sample["leftDepth"][idx][:-4])
            }

            # 添加多尺度数据
            if self.rescaled:
                item.update({
                    # 缩放后的 RGB
                    "leftRGB2": left_rgb2,      # [H/2,W/2,3] uint8
                    "leftRGB4": left_rgb4,      # [H/4,W/4,3] uint8
                    "rightRGB2": right_rgb2,    # [H/2,W/2,3] uint8
                    "rightRGB4": right_rgb4,    # [H/4,W/4,3] uint8
                    "upRGB2": up_rgb2,          # [H/2,W/2,3] uint8
                    "upRGB4": up_rgb4,          # [H/4,W/4,3] uint8
                    
                    # 缩放后的深度
                    "leftDepth2": left_depth2,  # [H/2,W/2] float32
                    "leftDepth4": left_depth4,  # [H/4,W/4] float32
                    "rightDepth2": right_depth2,
                    "rightDepth4": right_depth4,
                    "upDepth2": up_depth2,
                    "upDepth4": up_depth4
                })

            # 统一数据范围
            def normalize_depth(d):
                return (d - np.min(d)) / (np.max(d) - np.min(d) + 1e-6)  # 归一化到 [0,1]

            # 可选深度归一化
            if self.normalize:
                for k in item.keys():
                    if "Depth" in k:
                        item[k] = normalize_depth(item[k])

            return item

        except Exception as e:
            print(f"Error loading sample {idx}: {str(e)}")
            return {}

    def sample_human_like_camera_rotation(self):
        # 用角度范围（单位：度）模拟人手拍照的相机姿态
        pitch = np.deg2rad(np.random.uniform(00, 00))  # 上下仰视角 -30, 30
        yaw   = np.deg2rad(np.random.uniform(-00, 00))  # 左右转头角 -30, 30
        roll  = np.deg2rad(np.random.uniform(-00, 00))  # 微小翻滚

        # 绕 z（roll）, y（pitch）, x（yaw）轴旋转，顺序按摄影习惯选择 'xyz'
        rotation = R.from_euler('xyz', [pitch, yaw, roll], degrees=False)
        return rotation

    def _generate_perspective_view(self, pano_img,output_size=(256, 256),azimuth=None, elevation=None):
        if azimuth is None:
            azimuth = np.random.uniform(0, 360)
        if elevation is None:
            elevation = np.clip(np.random.normal(0, 30), -60, 60)
        
        # 实现透视投影生成逻辑
        pano_height, pano_width = pano_img.shape[:2]
    
        # 随机生成相机参数
        # rotation = R.random()
        # 将角度转换为弧度
        azimuth_rad = np.deg2rad(azimuth)
        elevation_rad = np.deg2rad(elevation)

        # 定义旋转顺序（例如：ZXY 对应航向-俯仰-横滚）
        # 组合旋转：初始调整 + 仰角 + 方位角
        rotation = (
            R.from_euler('x', -np.pi/2) *  # 初始调整：向下 90 度，使默认朝前
            R.from_euler('x', elevation_rad) *  # 仰角（上下俯仰）
            R.from_euler('y', azimuth_rad)     # 方位角（左右环视）
        )
        rotation_matrix = rotation.as_matrix()
        # rotation = self.sample_human_like_camera_rotation()
        # rotation_matrix = rotation.as_matrix()
        
        # 生成随机平移（限制在较小范围内）
        t = np.random.uniform(-0.2, 0.2, size=3)  # 减小平移范围
        
        # 透视投影模式
        use_perspective = True
        
        # 内参参数
        width, height = output_size
        fx, fy = 256.5892, 400.9520
        cx, cy = width / 2, height / 2
        K = np.array([[fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1]], dtype=np.float32)
        
        # 无畸变
        dist_coeffs = np.zeros(5, dtype=np.float32)
        
        # 生成像素网格
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        uv = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        
        # 归一化坐标
        normalized_pts = cv2.undistortPoints(
            uv.reshape(-1, 1, 2), K, dist_coeffs, None, None
        ).reshape(-1, 2)
        
        # 创建方向向量并归一化
        directions = np.hstack([normalized_pts, np.ones((len(normalized_pts), 1))])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        
        if use_perspective:
            world_dirs = (rotation_matrix @ directions.T).T + t  # 添加平移
            world_dirs /= np.linalg.norm(world_dirs, axis=1, keepdims=True)
            intersection_points = world_dirs
        else:
            world_dirs = (rotation_matrix @ directions.T).T
        
        # 转换为球面坐标
        x, y, z = intersection_points.T
        lon = np.arctan2(x, y)
        lat = np.arcsin(z)
        
        # UV坐标映射
        u_pano = ((lon + np.pi) / (2 * np.pi)) % 1.0 * pano_width
        v_pano = (0.5 - lat / np.pi) * pano_height
        
        # 边界处理
        u_pano = np.clip(u_pano, 0, pano_width - 1)
        v_pano = np.clip(v_pano, 0, pano_height - 1)
        
        # 重映射矩阵
        map_x = u_pano.reshape(height, width).astype(np.float32)
        map_y = v_pano.reshape(height, width).astype(np.float32)
        
        # 执行重映射
        generated_img = cv2.remap(
            pano_img, map_x, map_y, 
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP
        )
        
        # 相机位姿矩阵
        cam_pose = np.eye(4)
        cam_pose[:3, :3] = rotation_matrix
        cam_pose[:3, 3] = t  # 保留平移量
        
        return generated_img, K, dist_coeffs, cam_pose
    def _generate_perspective_view_torch(self, pano_img, output_size=(256, 256)):
        """
        生成透视投影视图（PyTorch 版本）
        返回:
            generated_img: [H, W, C] 的 torch.tensor
            K: 内参矩阵 [3, 3] 的 torch.tensor
            dist_coeffs: 畸变系数 [5] 的 torch.tensor
            cam_pose: 相机位姿 [4, 4] 的 torch.tensor
        """
        device = pano_img.device if isinstance(pano_img, torch.Tensor) else 'cpu'
        pano_img = torch.as_tensor(pano_img, device=device).float()  # 输入图像转为 tensor
        pano_height, pano_width = pano_img.shape[:2]

        # --- 随机生成相机参数 ---
        # 生成随机旋转矩阵（正交且行列式为1）
        q, _ = torch.linalg.qr(torch.randn(3, 3, device=device))  # QR分解生成正交基
        if torch.det(q) < 0: q *= -1  # 确保行列式为1
        rotation_matrix = q
        
        # 生成随机平移（小范围）
        t = torch.FloatTensor(3, device=device).uniform_(-0.02, 0.02)
        
        # --- 内参和畸变系数 ---
        width, height = output_size
        fx, fy = 128.5892, 127.9520
        cx, cy = width / 2, height / 2
        K = torch.tensor([[fx, 0, cx],
                        [0, fy, cy],
                        [0, 0, 1]], dtype=torch.float32, device=device)
        dist_coeffs = torch.zeros(5, device=device, dtype=torch.float32)
        
        # --- 生成像素网格 ---
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device), 
            torch.arange(width, device=device), 
            indexing='ij'
        )
        uv = torch.stack([xx.ravel(), yy.ravel()], dim=1).float()  # [N, 2]
        
        # --- 归一化坐标（手动去畸变） ---
        normalized_pts = (uv - torch.tensor([cx, cy], device=device)) / torch.tensor([fx, fy], device=device)
        
        # --- 构建方向向量并归一化 ---
        directions = torch.cat([normalized_pts, torch.ones(len(normalized_pts), 1, device=device)], dim=1)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)
        
        # --- 应用旋转和平移 ---
        world_dirs = torch.matmul(rotation_matrix, directions.t()).t() + t  # [N, 3]
        world_dirs = world_dirs / torch.norm(world_dirs, dim=1, keepdim=True)
        
        # --- 转换为球面坐标 ---
        x, y, z = world_dirs.t()
        lon = torch.atan2(x, y)  # 注意参数顺序与原代码一致
        lat = torch.asin(z)
        
        # --- UV坐标映射 ---
        u_pano = ((lon + math.pi) / (2 * math.pi)) % 1.0 * pano_width
        v_pano = (0.5 - lat / math.pi) * pano_height
        
        # 边界处理（防止浮点误差）
        u_pano = torch.clamp(u_pano, 0, pano_width - 1)
        v_pano = torch.clamp(v_pano, 0, pano_height - 1)
        
        # --- 构建重映射网格 ---
        # 转换为归一化坐标（grid_sample要求范围为[-1, 1]）
        map_x = (u_pano / (pano_width - 1)) * 2 - 1  # 归一化到 [-1, 1]
        map_y = (v_pano / (pano_height - 1)) * 2 - 1
        grid = torch.stack([map_x.reshape(height, width), 
                        map_y.reshape(height, width)], dim=-1).unsqueeze(0)  # [1, H, W, 2]
        
        # --- 执行重映射（使用grid_sample）---
        # 调整输入图像格式为 [N, C, H, W]
        if pano_img.ndim == 3:  # HWC -> CHW
            input_img = pano_img.permute(2, 0, 1).unsqueeze(0)
        else:
            input_img = pano_img.unsqueeze(0).unsqueeze(0)
        
        generated_img = F.grid_sample(
            input_img, grid, 
            mode='bilinear', 
            padding_mode='border',  # 使用 BORDER 模式（因坐标已裁剪）
            align_corners=False
        ).squeeze(0).permute(1, 2, 0)  # 恢复 HWC 格式
        
        # --- 构建相机位姿矩阵 ---
        cam_pose = torch.eye(4, device=device)
        cam_pose[:3, :3] = rotation_matrix
        cam_pose[:3, 3] = t
        
        return generated_img, K, dist_coeffs, cam_pose

    def _generate_fisheye_view(self, pano_img, output_size=(256, 256),azimuth=None, elevation=None):
        if azimuth is None:
            azimuth = np.random.uniform(0, 360)
        if elevation is None:
            elevation = np.clip(np.random.normal(0, 30), -60, 60)
        # 实现鱼眼投影生成逻辑
        pano_height, pano_width = pano_img.shape[:2]

        # 随机生成相机位姿
        # rotation = R.random()
        azimuth_rad = np.deg2rad(azimuth)
        elevation_rad = np.deg2rad(elevation)

        # 定义旋转顺序（例如：ZXY 对应航向-俯仰-横滚）
        # 组合旋转：初始调整 + 仰角 + 方位角
        rotation = (
            R.from_euler('x', -np.pi/2) *  # 初始调整：向下 90 度，使默认朝前
            R.from_euler('x', elevation_rad) *  # 仰角（上下俯仰）
            R.from_euler('y', azimuth_rad)     # 方位角（左右环视）
        )
        rotation_matrix = rotation.as_matrix()

        # 生成随机平移（在半径0.4的球体内）
        t = np.random.uniform(-0.02, 0.02, size=3)
        # t = np.zeros(3)
        while np.linalg.norm(t) > 1.5:
            t = np.random.uniform(-0.02, 0.02, size=3)

        # 鱼眼相机参数设置
        width, height = output_size
        fx = fy = 120.0
        cx, cy = width / 2, height / 2
        K = np.array([[fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1]], dtype=np.float32)

        # 鱼眼畸变系数 (k1, k2, k3, k4)
        k1 = -0.20278933896605422
        k2 = 0.08288339931995303
        k3 = -0.06689834182401695
        k4 = 0.023465066104937603
        dist_coeffs = np.array([k1, k2, k3, k4], dtype=np.float32)

        # 生成像素坐标网格
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        uv = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

        # 鱼眼去畸变处理（反向映射）
        normalized_pts = cv2.fisheye.undistortPoints(
            uv.reshape(-1, 1, 2), K, dist_coeffs, None, None
        ).reshape(-1, 2)

        # 创建方向向量并归一化
        directions = np.hstack([normalized_pts, np.ones((len(normalized_pts), 1))])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)

        # 转换到世界坐标系方向
        world_dirs = directions @ rotation_matrix.T

        # 计算射线与球面的交点
        t = t.astype(np.float32)
        t_dot_dir = np.dot(world_dirs, t)
        a, b = 1.0, 2 * t_dot_dir
        c = np.dot(t, t) - 1.0
        discriminant = b**2 - 4 * a * c
        sqrt_discriminant = np.sqrt(np.maximum(discriminant, 0))
        s = (-b + sqrt_discriminant) / (2 * a)

        # 计算3D交点坐标
        intersection_points = t + s[:, np.newaxis] * world_dirs
        x, y, z = intersection_points.T

        # 修正经度和纬度计算
        lon = np.arctan2(x, y)  # 经度基于x和z坐标
        lat = np.arcsin(z)      # 纬度基于y坐标

        # 转换为全景图坐标并处理边界
        u_pano = ((lon + np.pi) / (2 * np.pi)) * pano_width
        u_pano = np.mod(u_pano, pano_width)  # 使用模运算循环水平坐标
        v_pano = ((np.pi / 2 - lat) / np.pi) * pano_height
        u_pano = np.clip(u_pano, 0, pano_width - 1)
        v_pano = np.clip(v_pano, 0, pano_height - 1)

        # 生成重映射坐标
        map_x = u_pano.reshape(height, width).astype(np.float32)
        map_y = v_pano.reshape(height, width).astype(np.float32)

        # 执行重映射并处理边界
        generated_img = cv2.remap(
            pano_img, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP
        )

        # 应用圆形掩膜
        radius_map = np.sqrt((xx - cx)**2 + (yy - cy)**2)
        mask = radius_map <= fx
        if len(generated_img.shape) == 3:
            generated_img[~mask] = [0, 0, 0]
        else:
            generated_img[~mask] = 0

        # 构造相机位姿矩阵
        cam_pose = np.eye(4)
        cam_pose[:3, :3] = rotation_matrix
        cam_pose[:3, 3] = t

        return generated_img, K, dist_coeffs, cam_pose


    def _generate_fisheye_view_torch(self, pano_img, output_size=(256, 256)):
        """
        生成鱼眼投影视图（PyTorch 版本）
        返回:
            generated_img: [H, W, C] 的 torch.tensor
            K: 内参矩阵 [3, 3] 的 torch.tensor
            dist_coeffs: 畸变系数 [4] 的 torch.tensor
            cam_pose: 相机位姿 [4, 4] 的 torch.tensor
        """
        device = pano_img.device if isinstance(pano_img, torch.Tensor) else 'cpu'
        pano_img = torch.as_tensor(pano_img, device=device).float()  # 输入图像转为 tensor
        pano_height, pano_width = pano_img.shape[:2]

        # --- 随机生成相机参数 ---
        # 生成随机旋转矩阵（通过QR分解）
        q, _ = torch.linalg.qr(torch.randn(3, 3, device=device))
        if torch.det(q) < 0: q *= -1
        rotation_matrix = q
        
        # 生成随机平移（限制在半径1.5范围内）
        t = torch.zeros(3, device=device)
        while torch.norm(t) > 1.5:
            t = torch.FloatTensor(3, device=device).uniform_(-0.02, 0.02)

        # --- 鱼眼相机参数 ---
        width, height = output_size
        fx = fy = 120.0
        cx, cy = width / 2, height / 2
        K = torch.tensor([[fx, 0, cx],
                        [0, fy, cy],
                        [0, 0, 1]], dtype=torch.float32, device=device)
        
        # 鱼眼畸变系数
        k1, k2, k3, k4 = -0.20278933896605422, 0.08288339931995303, -0.06689834182401695, 0.023465066104937603
        dist_coeffs = torch.tensor([k1, k2, k3, k4], dtype=torch.float32, device=device)

        # --- 生成像素网格 ---
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device), 
            torch.arange(width, device=device), 
            indexing='ij'
        )
        uv = torch.stack([xx.ravel(), yy.ravel()], dim=1).float()  # [N, 2]

        # --- 鱼眼去畸变（手动实现）---
        # 将像素坐标转换为归一化平面坐标
        normalized_pts = (uv - torch.tensor([cx, cy], device=device)) / torch.tensor([fx, fy], device=device)
        
        # 应用鱼眼畸变模型（反向映射）
        r = torch.norm(normalized_pts, dim=1)
        theta = r  # 等距投影模型假设 theta = r
        
        # 畸变多项式：theta_d = theta*(1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
        theta_d = theta * (1 + dist_coeffs[0]*theta**2 + dist_coeffs[1]*theta**4 + 
                        dist_coeffs[2]*theta**6 + dist_coeffs[3]*theta**8)
        
        # 计算去畸变后的归一化坐标
        scale = torch.where(r > 1e-6, theta_d / r, torch.ones_like(r))
        undistorted_pts = normalized_pts * scale.unsqueeze(1)

        # --- 构建方向向量 ---
        directions = torch.cat([undistorted_pts, torch.ones(len(undistorted_pts), 1, device=device)], dim=1)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)

        # --- 转换到世界坐标系 ---
        world_dirs = torch.matmul(directions, rotation_matrix.T)  # [N, 3]

        # --- 射线与球面交点计算 ---
        t_dot_dir = torch.sum(world_dirs * t, dim=1)
        a = 1.0
        b = 2 * t_dot_dir
        c = torch.sum(t**2) - 1.0  # 球面方程 ||x - t||^2 = 1
        
        discriminant = b**2 - 4 * a * c
        sqrt_discriminant = torch.sqrt(torch.clamp(discriminant, min=0))
        s = (-b + sqrt_discriminant) / (2 * a)
        
        intersection_points = t + s.unsqueeze(1) * world_dirs

        # --- 转换为球面坐标 ---
        x, y, z = intersection_points.T
        lon = torch.atan2(x, y)
        lat = torch.asin(z)

        # --- 计算全景图UV坐标 ---
        u_pano = ((lon + math.pi) / (2 * math.pi)) * pano_width
        u_pano = torch.remainder(u_pano, pano_width)  # 循环边界
        v_pano = ((math.pi/2 - lat) / math.pi) * pano_height
        u_pano = torch.clamp(u_pano, 0, pano_width-1)
        v_pano = torch.clamp(v_pano, 0, pano_height-1)

        # --- 构建重映射网格 ---
        map_x = (u_pano / (pano_width-1)) * 2 - 1  # 归一化到[-1, 1]
        map_y = (v_pano / (pano_height-1)) * 2 - 1
        grid = torch.stack([map_x.reshape(height, width), 
                        map_y.reshape(height, width)], dim=-1).unsqueeze(0)

        # --- 执行重映射 ---
        if pano_img.ndim == 3:
            input_img = pano_img.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
        else:
            input_img = pano_img.unsqueeze(0).unsqueeze(0)
        
        generated_img = torch.nn.functional.grid_sample(
            input_img, grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        ).squeeze(0).permute(1, 2, 0)

        # --- 应用圆形掩膜 ---
        radius_map = torch.sqrt((xx - cx)**2 + (yy - cy)**2)
        mask = radius_map <= (fx * 0.9)  # 保留90%半径范围
        if generated_img.shape[-1] == 3:
            generated_img[~mask] = torch.tensor([0, 0, 0], device=device)
        else:
            generated_img[~mask] = 0

        # --- 构造相机位姿矩阵 ---
        cam_pose = torch.eye(4, device=device)
        cam_pose[:3, :3] = rotation_matrix
        cam_pose[:3, 3] = t

        return generated_img, K, dist_coeffs, cam_pose
    def _gen_perspective(self, pano_tensor, output_size=(640, 480)):
        # H, W = pano_tensor.shape[1:]
        W, H = output_size
        device = pano_tensor.device
        
        # 随机生成内参
        K = torch.eye(3, device=device)
        K[0,0] = torch.randint(200, 400, (1,), device=device)
        K[1,1] = torch.randint(200, 400, (1,), device=device)
        K[0,2] = torch.randint(int(W*0.4), int(W*0.6), (1,), device=device)
        K[1,2] = torch.randint(int(H*0.4), int(H*0.6), (1,), device=device)
        
        # 随机生成位姿
        pose = torch.eye(4, device=device)
        pose[:3,:3] = torch.tensor(R.random().as_matrix(), device=device).float()
        pose[:3,3] = torch.randn(3, device=device) * 0.1
        
        # 生成投影网格
        grid = self._create_projection_grid(K, pose, (H, W)).unsqueeze(0)
        
        # 重采样
        view = F.grid_sample(
            pano_tensor.unsqueeze(0),
            grid,
            mode='bilinear',
            padding_mode='border'
        )[0]
        
        return view, K, pose

    def _create_projection_grid(self, K, pose, size):
        H, W = size
        device = K.device
        
        # 生成归一化设备坐标 (align_corners=True对应方式)
        x = torch.linspace(-1, 1, W, device=device)  # 宽度方向
        y = torch.linspace(-1, 1, H, device=device)  # 高度方向
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        uv = torch.stack([xx, yy], dim=-1)  # [H,W,2]
        
        # 转换为相机坐标 (考虑内参)
        directions = torch.zeros(H, W, 3, device=device)
        directions[...,0] = (uv[...,0] * W/2 - K[0,2]) / K[0,0]  # X = (u - cx)/fx
        directions[...,1] = (uv[...,1] * H/2 - K[1,2]) / K[1,1]  # Y = (v - cy)/fy
        directions[...,2] = 1.0
        directions = F.normalize(directions, p=2, dim=-1)  # 单位向量
        
        # 应用位姿变换 (相机到世界坐标系)
        R_w2c = pose[:3,:3]
        t_w2c = pose[:3,3]
        world_dirs = directions @ R_w2c.T + t_w2c
        
        # 转换为球面坐标
        x, y, z = world_dirs.unbind(-1)
        lon = torch.atan2(y, x)                 # 经度 (注意XY交换)
        lat = torch.asin(z / torch.norm(world_dirs, dim=-1))
        
        # 映射到全景图UV
        u_pano = (lon + math.pi) / (2*math.pi)  # [0,1]
        v_pano = (lat + math.pi/2) / math.pi    # [0,1]
        
        # 转换为网格坐标
        grid_x = u_pano * 2 - 1  # [-1,1]
        grid_y = v_pano * 2 - 1
        return torch.stack([grid_x, grid_y], dim=-1)  # [H,W,2]

    def _gen_fisheye(self, pano_tensor, output_size=(640, 480), random_pose=True):
        """
        从全景图张量生成鱼眼视角图像 (PyTorch 版本)
        参数：
            pano_tensor: 输入全景图张量 (C, H, W)
            output_size: 输出图像尺寸 (宽, 高)
            random_pose: 是否生成随机相机位姿
        返回：
            view: 鱼眼图像张量 (C, H, W)
            K: 相机内参矩阵 (3,3)
            D: 鱼眼畸变系数 (4,)
            pose: 相机位姿矩阵 (4,4)
        """
        device = pano_tensor.device
        C, pano_H, pano_W = pano_tensor.shape
        W, H = output_size
        # H, W = pano_tensor.shape[1:]

        # 生成随机位姿
        if random_pose:
            rotation = R.random().as_matrix()
            R_tensor = torch.tensor(rotation, device=device).float()
            
            # 生成随机平移 (在半径0.4的球体内)
            t = torch.rand(3, device=device) * 0.4 - 0.2
            while torch.norm(t) > 0.4:
                t = torch.rand(3, device=device) * 0.4 - 0.2
        else:
            R_tensor = torch.eye(3, device=device)
            t = torch.zeros(3, device=device)

        # 鱼眼相机参数
        fx = fy = 500.0
        cx, cy = W/2, H/2
        K = torch.tensor([[fx, 0, cx],
                        [0, fy, cy],
                        [0, 0, 1]], device=device)
        
        # 鱼眼畸变系数 (保持与原始实现一致)
        D = torch.tensor([-0.202789, 0.0828834, -0.0668983, 0.0234651], device=device)

        # 生成投影网格
        grid = self._create_fisheye_grid(
            K=K, D=D,
            pose_R=R_tensor,
            pose_t=t,
            pano_size=(pano_H, pano_W),
            output_size=output_size,
            device=device
        ).unsqueeze(0)

        # 重采样
        view = F.grid_sample(
            pano_tensor.unsqueeze(0),  # 添加batch维度
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        )[0]

        # 应用圆形掩膜
        xx, yy = torch.meshgrid(torch.arange(W, device=device), 
                            torch.arange(H, device=device), indexing='xy')
        radius_map = torch.sqrt((xx - cx)**2 + (yy - cy)**2)
        mask = radius_map <= fx
        view[:, ~mask] = 0

        # 构造位姿矩阵
        pose = torch.eye(4, device=device)
        pose[:3, :3] = R_tensor
        pose[:3, 3] = t

        return view, K, D, pose

    def _create_fisheye_grid(self, K, D, pose_R, pose_t, pano_size, output_size, device):
        """生成鱼眼投影网格"""
        W, H = output_size
        pano_H, pano_W = pano_size

        # 生成像素坐标 (归一化设备坐标)
        xx, yy = torch.meshgrid(
            torch.linspace(-1, 1, W, device=device),
            torch.linspace(-1, 1, H, device=device),
            indexing='xy'
        )
        uv = torch.stack([xx, yy], dim=-1)  # [H,W,2]

        # 鱼眼畸变逆向映射
        normalized_pts = self._undistort_points(uv, K, D)  # [H,W,2]

        # 构建射线方向 (齐次坐标)
        directions = torch.cat([
            normalized_pts,
            torch.ones(H, W, 1, device=device)
        ], dim=-1)  # [H,W,3]
        directions = F.normalize(directions, p=2, dim=-1)

        # 应用位姿变换
        world_dirs = directions @ pose_R.T + pose_t  # [H,W,3]

        # 射线与球面求交 (单位球面)
        a = 1.0
        b = 2 * torch.sum(world_dirs * pose_t, dim=-1)
        c = torch.sum(pose_t**2, dim=-1) - 1.0
        discriminant = b**2 - 4*a*c
        sqrt_discriminant = torch.sqrt(torch.clamp(discriminant, min=0))
        s = (-b + sqrt_discriminant) / (2*a)

        # 计算3D交点
        intersection = pose_t + s.unsqueeze(-1) * world_dirs  # [H,W,3]

        # 转换为球面坐标
        x, y, z = intersection.unbind(-1)
        lon = torch.atan2(x, y)  # 经度
        lat = torch.asin(z)       # 纬度

        # 转换为全景图UV坐标
        u_pano = (lon + torch.pi) / (2*torch.pi) * pano_W
        v_pano = (torch.pi/2 - lat) / torch.pi * pano_H

        # 生成归一化网格 [-1, 1]
        grid_x = (u_pano / pano_W) * 2 - 1
        grid_y = (v_pano / pano_H) * 2 - 1
        return torch.stack([grid_x, grid_y], dim=-1)  # [H,W,2]

    def _undistort_points(self, uv, K, D):
        """PyTorch实现的鱼眼去畸变逆向映射"""
        # 将归一化坐标转换为像素坐标
        fx, fy = K[0,0], K[1,1]
        cx, cy = K[0,2], K[1,2]
        
        # 反向归一化 (从[-1,1]到像素坐标)
        uv_pixel = (uv + 1) / 2 * torch.tensor([K[0,2]*2, K[1,2]*2], device=uv.device)
        
        # 转换为归一化相机坐标
        x = (uv_pixel[...,0] - cx) / fx
        y = (uv_pixel[...,1] - cy) / fy
        pts = torch.stack([x, y], dim=-1)
        
        # 迭代求解逆向畸变 (简化版，实际需要更多迭代步骤)
        for _ in range(5):
            r2 = torch.sum(pts**2, dim=-1)
            scale = (1 + D[0]*r2 + D[1]*r2**2 + D[2]*r2**3 + D[3]*r2**4)
            pts = pts / scale.unsqueeze(-1)
        
        return pts
    # def __getitem__(self, idx):
    #     # 加载基础数据并转换为张量
    #     # base = {
    #     #     'leftRGB': self.pilToTensor(Image.open(self.sample["leftRGB"][idx])),
    #     #     'rightRGB': self.pilToTensor(Image.open(self.sample["rightRGB"][idx])),
    #     #     'upRGB': self.pilToTensor(Image.open(self.sample["upRGB"][idx])),
    #     #     'leftDepth': torch.from_numpy(self._load_depth(self.sample["leftDepth"][idx])).unsqueeze(0),
    #     # }
    #     base = {
    #         'leftRGB': cv2.imread(self.sample["leftRGB"][idx]),
    #         'rightRGB': cv2.imread(self.sample["rightRGB"][idx]),
    #         'upRGB': cv2.imread(self.sample["upRGB"][idx]),
    #         'leftDepth': self._load_depth(self.sample["leftDepth"][idx]),
    #     }
    #     cv2.imwrite('results/leftRGB.png',base['leftRGB'])
    #     cv2.imwrite('results/rightRGB.png',base['rightRGB'])
    #     cv2.imwrite('results/upRGB.png',base['upRGB'])
    #     cv2.imwrite('results/leftDepth.png',base['leftDepth'])
    #     # 生成随机视角
    #     num_views = 6
    #     imgs, poses, Ks, types = [], [], [], []
    #     view_counter = 0
    #     # 遍历三组基础组合
    #     for combo in ['left', 'right', 'up']:
    #         # 拼接全景（示例简化，需实现实际拼接逻辑）
    #         # combined_pano = torch.cat([base[f"{combo[0]}RGB"], base[f"{combo[1]}RGB"]], dim=-1)
    #         combined_pano = base[f"{combo}RGB"]
    #         # 每组生成2个视角
    #         for _ in range(6):
    #             if torch.rand(1) < 0.5:
    #                 # view, K, pose = self._gen_perspective(combined_pano)
    #                 view, K,D, pose = self._generate_perspective_view(combined_pano)
    #                 types.append(0)
    #                 proj_type = "perspective"
    #             else:
    #                 # view, K,D, pose = self._gen_fisheye(combined_pano)
    #                 view, K, D, pose = self._generate_fisheye_view(combined_pano)
    #                 types.append(1)
    #                 proj_type = "fisheye" 
    #             # cv2.imshow('view',view)
    #             # cv2.waitKey(0)
    #             # 保存生成图像（包含元信息）
    #             save_path = f"results/{combo}_{proj_type}_{view_counter}.png"
    #             # cv2.imwrite(
    #             #     save_path,
    #             #     cv2.cvtColor(view , cv2.COLOR_RGB2BGR)  # OpenCV需要BGR格式
    #             # )
    #             cv2.imwrite(save_path, view )
    #             view_counter += 1
    #             # imgs.append(view)
    #             # poses.append(pose)
    #             # Ks.append(K)
    #             # 转换为张量并标准化
    #             img_tensor = torch.from_numpy(view).permute(2,0,1).float() / 255.0  # [C,H,W]
    #             K_tensor = torch.from_numpy(K).float()
    #             pose_tensor = torch.from_numpy(pose).float()
                
    #             imgs.append(img_tensor)
    #             poses.append(pose_tensor)
    #             Ks.append(K_tensor)
    #             # types.append(types)

    #     # 转换为批量张量
    #     batch = {
    #         'views': {
    #             'images': torch.stack(imgs),          # [6,C,H,W]
    #             'poses': torch.stack(poses),          # [6,4,4]
    #             'intrinsics': torch.stack(Ks),        # [6,3,3]
    #             'types': torch.tensor(types, dtype=torch.int64)  # [6]
    #         },
    #         'targets': {
    #             'depth': torch.from_numpy(base['leftDepth']).unsqueeze(0)            # [1,H,W]
    #         }
    #     }
    #     return batch
    def _render_oblique_view(self,
        left_rgb: torch.Tensor,
        left_depth_pred: torch.Tensor,
        baseline: float,
        angle_deg: float,  # 基线方向与x轴夹角(单位:度)
        depth_thres: float,
        save_path: str,
        name: str,
        counter: int,
        save: bool
    ):
        """
        渲染沿x-y平面任意方向的斜向视差视图
        
        参数:
        - left_rgb: 左侧RGB图像 [1, C, H, W]
        - left_depth_pred: 左侧深度图 [1, 1, H, W]
        - baseline: 基线长度
        - angle_deg: 基线方向与x轴夹角(0°=水平向右, 90°=垂直向上)
        - depth_thres: 深度阈值
        - save_path: 结果保存路径
        - name: 文件名标识
        - counter: 文件计数标识
        - save: 是否保存文件
        """
        # 确保输入为单批次
        assert left_rgb.shape[0] == 1, "Input batch size must be 1"
        
        # 获取设备信息和图像尺寸
        device = left_rgb.device
        _, _, height, width = left_rgb.shape
        
        try:
            # --- 参数计算 ---
            theta_rad = math.radians(angle_deg)
            bx = baseline * math.cos(theta_rad)  # x轴基线分量
            by = baseline * math.sin(theta_rad)  # y轴基线分量
            if save:
                # --- 输入可视化 (同原函数) ---
                left_rgb_np = left_rgb.squeeze(0).permute(1,2,0).detach().cpu().numpy()
                plt.imsave(os.path.join(save_path, f"{counter}_{name}_left_rgb.png"), np.clip(left_rgb_np, 0, 1))
                depth_norm = left_depth_pred.squeeze().detach().cpu().numpy()
                depth_norm = (depth_norm - depth_norm.min()) / (depth_norm.max() - depth_norm.min())
                plt.imsave(os.path.join(save_path, f"{counter}_{name}_left_depth.png"), depth_norm, cmap='viridis')

            # --- 球面网格生成与可视化 (同原函数) ---
            uvgrid = S360.grid.create_image_grid(width, height).to(device)
            sgrid = S360.grid.create_spherical_grid(width).to(device)
            if save:
                theta = sgrid[0, 0, :, :].detach().cpu().numpy()
                phi = sgrid[0, 1, :, :].detach().cpu().numpy()
                plt.figure(figsize=(10,4))
                plt.subplot(1,2,1), plt.imshow(theta, cmap='jet'), plt.title('Theta (polar angle)')
                plt.subplot(1,2,2), plt.imshow(phi, cmap='jet'), plt.title('Phi (azimuth angle)')
                plt.savefig(os.path.join(save_path, f"{counter}_{name}_spherical_grid.png"))
                plt.close()

            # --- 扩展网格到批处理维度 ---
            rads = sgrid.expand(1, -1, -1, -1)
            uv = uvgrid.expand(1, -1, -1, -1)

            # --- 核心修改: 斜向视差计算 ---
            # 计算x分量对视差的影响
            disp_x_phi = S360.derivatives.dphi_horizontal(rads, left_depth_pred, bx)
            disp_x_theta = S360.derivatives.dtheta_horizontal(rads, left_depth_pred, bx)
            
            # 计算y分量对视差的影响 (垂直方向仅影响theta)
            disp_y_theta = S360.derivatives.dtheta_vertical(rads, left_depth_pred, by)
            
            # 合并视差分量
            disp_phi = disp_x_phi
            disp_theta = disp_x_theta + disp_y_theta
            disp = torch.cat([disp_phi, disp_theta], dim=1)
            if save:
                # --- 视差场可视化 (同原函数) ---
                delta_u = disp[0,0].detach().cpu().numpy()
                delta_v = disp[0,1].detach().cpu().numpy()
                step = 10
                y, x = np.mgrid[0:height:step, 0:width:step]
                plt.quiver(x, y, delta_u[::step,::step], delta_v[::step,::step], scale=50)
                plt.title(f"Oblique Disparity @ {angle_deg}°")
                plt.savefig(os.path.join(save_path, f"{counter}_{name}_disp_quiver.png"))
                plt.close()
                plt.imshow(np.sqrt(delta_u**2 + delta_v**2), cmap='hot')
                plt.colorbar(), plt.savefig(os.path.join(save_path, f"{counter}_{name}_disp_mag.png")), plt.close()

            # --- 渲染坐标计算与修正 ---
            render_coords = uv + disp
            render_coords[:,0] = (render_coords[:,0] + width) % width  # 水平方向模运算
            render_coords[:,1] = torch.clamp(render_coords[:,1], 0, height-1)  # 垂直方向限幅
            render_coords[torch.isnan(render_coords)] = 0.0
            render_coords[torch.isinf(render_coords)] = 0.0

            # --- 渲染执行 (同原函数) ---
            right_rgb_t, render_mask = L.splatting.render(
                left_rgb, left_depth_pred, render_coords, max_depth=depth_thres)
            if save:
                plt.imsave(os.path.join(save_path, f"{counter}_{name}_render_mask.png"), 
                        render_mask.squeeze().cpu().numpy(), cmap='gray')

            # --- 后处理与保存 ---
            right_rgb_np = right_rgb_t.squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy()
            cv2.imwrite(os.path.join(save_path, f"{counter}_{name}_oblique.png"), 
                    (right_rgb_np[:,:,::-1]*255).astype(np.uint8))
            return right_rgb_t, render_mask
        except Exception as e:
            print(f"斜向渲染失败: {str(e)}")
            raise

    def __getitem1__(self, idx):
        # 加载基础数据
        base = {
            'leftRGB': cv2.imread(self.sample["leftRGB"][idx]),
            'leftDepth': self._load_depth(self.sample["leftDepth"][idx]),
        }
        
        # 转换为张量
        left_rgb_tensor = torch.from_numpy(base['leftRGB']).permute(2,0,1).float() / 255.0
        left_depth_tensor = torch.from_numpy(base['leftDepth']).unsqueeze(0)
        left_depth_tensor = torch.clamp(left_depth_tensor, 0, 10)
        
        imgs, poses, Ks, types = [], [], [], []
        
        # --- 主视图生成8个视角 ---
        main_world_pos = np.array([0.0, 0.0, 0.0])
        self._generate_views_for_panorama(
            base['leftRGB'], main_world_pos, 
            num_views=8, imgs=imgs, poses=poses, Ks=Ks, types=types
        )
        
        # --- 生成3个斜视图 ---
        num_oblique_views = 3
        for oblique_idx in range(num_oblique_views):
            # 随机生成斜向参数
            angle_deg = np.random.uniform(0, 90)
            baseline = np.random.uniform(0, 0.26)
            angle_rad = math.radians(angle_deg)
            
            # 计算斜向位置
            # oblique_world_pos = np.array([
            #     baseline * math.cos(angle_rad),
            #     baseline * math.sin(angle_rad),
            #     0.0
            # ])
            oblique_world_pos = np.array([
                0,
                baseline,
                0.0
            ])            
            # 渲染斜向视图
            oblique_rgb, oblique_mask = self._render_oblique_view(
                left_rgb=left_rgb_tensor.unsqueeze(0),
                left_depth_pred=left_depth_tensor.unsqueeze(0),
                baseline=baseline,
                angle_deg=angle_deg,
                depth_thres=10.0,
                save_path="results/oblique",
                name=f"v{oblique_idx}_a{int(angle_deg)}_b{baseline:.2f}",
                counter=0,
                save=False
            )
            
            # 转换斜视RGB为numpy格式
            oblique_rgb_np = (oblique_rgb.squeeze(0).permute(1,2,0).numpy() * 255).astype(np.uint8)
            
            # 为斜视图生成8个视角
            self._generate_views_for_panorama(
                oblique_rgb_np, oblique_world_pos,
                num_views=8, imgs=imgs, poses=poses, Ks=Ks, types=types,
                view_prefix=f"oblique_{oblique_idx}"
            )
        
        # --- 构建最终批量数据 ---
        batch = {
            'views': {
                'images': torch.stack(imgs),
                'poses': torch.stack(poses),
                'intrinsics': torch.stack(Ks),
                'types': torch.tensor(types)
            },
            'targets': {
                'depth': left_depth_tensor,
                'oblique_mask': oblique_mask
            }
        }
        return batch

    def _generate_views_for_panorama(self, panorama_rgb, world_position, 
                                num_views=8, imgs=None, poses=None, 
                                Ks=None, types=None, view_prefix=""):
        # 确保传入的列表可写
        imgs = imgs if imgs is not None else []
        poses = poses if poses is not None else []
        Ks = Ks if Ks is not None else []
        types = types if types is not None else []
        
        # 方位角均匀分布，俯仰角正态分布
        azimuths = np.linspace(0, 360, num_views, endpoint=False)
        elevations = np.clip(np.random.normal(0, 30, num_views), -60, 60)
        
        for i in range(num_views):
            # 随机选择投影类型 (0:透视, 1:鱼眼)
            if i % 2 == 0:  # 偶数索引为透视，奇数索引为鱼眼
                img, K, D, pose = self._generate_perspective_view(
                    panorama_rgb, 
                    azimuth=azimuths[i],
                    elevation=elevations[i]
                )
                proj_type = 0
            else:
                img, K, D, pose = self._generate_fisheye_view(
                    panorama_rgb,
                    azimuth=azimuths[i],
                    elevation=elevations[i]
                )
                proj_type = 1
            
            # 调整坐标系
            world_pose = pose.copy()
            world_pose[:3, 3] += world_position
            
            # 保存调试信息
            cv2.imwrite(f"results/{view_prefix}_{i}_type{proj_type}.png", img)
            
            # 转换为张量
            img_tensor = torch.from_numpy(img).permute(2,0,1).float() / 255.0
            K_tensor = torch.from_numpy(K).float()
            pose_tensor = torch.from_numpy(world_pose).float()
            
            # 收集数据
            imgs.append(img_tensor)
            poses.append(pose_tensor)
            Ks.append(K_tensor)
            types.append(proj_type)


    # def __getitem__(self, idx):
    #     # 加载基础数据
    #     base = {
    #         'leftRGB': cv2.imread(self.sample["leftRGB"][idx]),
    #         'leftDepth': self._load_depth(self.sample["leftDepth"][idx]),
    #     }

    #     # --- 随机生成斜向参数 ---
    #     angle_deg = np.random.uniform(0, 90)  # 0~90度范围
    #     baseline = np.random.uniform(0, 0.26)  # 基线长度0~0.26米
    #     angle_rad = math.radians(angle_deg)
        
    #     # 计算斜向位置
    #     world_positions = {
    #         'main': np.array([0.0, 0.0, 0.0]),
    #         'oblique': np.array([
    #             baseline * math.cos(angle_rad),
    #             baseline * math.sin(angle_rad),
    #             0.0
    #         ])
    #     }
    #     # world_positions = {
    #     #     'main': torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
    #     #     'oblique': torch.tensor([baseline * math.cos(angle_rad), baseline * math.sin(angle_rad), 0.0], dtype=torch.float32)
    #     # }
    #     # 转换为张量
    #     left_rgb_tensor = torch.from_numpy(base['leftRGB']).permute(2,0,1).float() / 255.0
    #     left_depth_tensor = torch.from_numpy(base['leftDepth']).unsqueeze(0)
    #     left_depth_tensor = torch.clamp(left_depth_tensor, 0, 10)
    #     # 生成数据容器
    #     imgs, poses, Ks, types = [], [], [], []

    #     # --- 渲染斜向视图 ---
    #     oblique_rgb, oblique_mask = self._render_oblique_view(
    #         left_rgb=left_rgb_tensor.unsqueeze(0),
    #         left_depth_pred=left_depth_tensor.unsqueeze(0),
    #         baseline=baseline,  # 使用随机生成的baseline
    #         angle_deg=angle_deg,  # 使用随机生成的angle_deg
    #         depth_thres=10.0,
    #         save_path="",
    #         name=f"a{int(angle_deg)}_b{baseline:.2f}",  # 在文件名中记录参数
    #         counter=0,
    #         save=False
    #     )
    #     # 添加斜向视图数据
    #     # imgs.append(oblique_rgb.squeeze(0))
    #     # poses.append(torch.tensor(world_positions['oblique'], dtype=torch.float32))
    #     # Ks.append(torch.eye(3, dtype=torch.float32))  # 全景相机内参设为单位矩阵
    #     # types.append(2)  # 斜向视图类型标识

    #     # --- 第二阶段：生成多视角投影视图 ---
    #     # 遍历所有基础位置（包括主位置和斜向位置）
    #     for pos_name in ['main', 'oblique']:
    #         # 获取当前全景图
    #         current_rgb = base['leftRGB'] if pos_name == 'main' else ((oblique_rgb.squeeze(0).permute(1,2,0).numpy())* 255.0).astype(np.uint8)   
            
    #         # 生成3种视角（2透视+1鱼眼）
    #         for view_idx in range(10):
    #             # 随机选择投影类型
    #             if view_idx < 2:  # 透视投影
    #                 img, K, D, pose = self._generate_perspective_view(current_rgb)
    #                 proj_type = 0
    #             else:  # 鱼眼投影
    #                 img, K, D, pose = self._generate_fisheye_view(current_rgb)
    #                 proj_type = 1
                
    #             # 转换坐标系
    #             world_pose = pose.copy()
    #             world_pose[:3, 3] += world_positions[pos_name]  # 叠加基础位置偏移
    #             # 保存调试信息
    #             cv2.imwrite(f"results/{combo}_{proj_type}_{len(imgs)}.png", img)
    #             # # 转换为张量
    #             img_tensor = torch.from_numpy(img).permute(2,0,1).float() / 255.0
    #             K_tensor = torch.from_numpy(K).float()
    #             pose_tensor = torch.from_numpy(world_pose).float()
    #             #     # 转换坐标系 (PyTorch Tensor版本)
    #             # world_pose = pose.clone()  # 使用clone()替代copy()
                
    #             # # 确保world_positions[pos_name]是Tensor且在同一设备
    #             # offset = torch.tensor(world_positions[pos_name], 
    #             #                     dtype=world_pose.dtype,
    #             #                     device=world_pose.device)
                
    #             # # 叠加基础位置偏移 (前3个元素是平移分量)
    #             # world_pose[:3, 3] += offset  # 直接操作Tensor
    #             # 保存数据
    #             imgs.append(img_tensor)
    #             poses.append(pose_tensor)
    #             Ks.append(K_tensor)
    #             types.append(proj_type)

    #     # --- 构建最终批量数据 ---
    #     batch = {
    #         'views': {
    #             'images': torch.stack(imgs),        # [N, 3, H, W]
    #             'poses': torch.stack(poses),        # [N, 4, 4]
    #             'intrinsics': torch.stack(Ks),      # [N, 3, 3]
    #             'types': torch.tensor(types)        # [N]
    #         },
    #         'targets': {
    #             'depth': left_depth_tensor,          # [1, H, W]
    #             'oblique_mask': oblique_mask         # [1, H, W]
    #         }
    #     }
    #     return batch
    def __getitem__(self, idx):
        # 加载基础数据
        base = {
            'leftRGB': cv2.imread(self.sample["leftRGB"][idx]),
            'rightRGB': cv2.imread(self.sample["rightRGB"][idx]),
            'upRGB': cv2.imread(self.sample["upRGB"][idx]),
            'leftDepth': self._load_depth(self.sample["leftDepth"][idx]),
            'rightDepth': self._load_depth(self.sample["rightDepth"][idx]),
            'upDepth': self._load_depth(self.sample["upDepth"][idx]),
        }

        # 定义各全景在世界坐标系中的位置 (相对left中心)
        world_positions = {
            'left': np.array([0.0, 0.0, 0.0]),
            'right': np.array([0.26, 0.0, 0.0]),  # X轴正方向偏移
            'up': np.array([0.0, 0.26, 0.0])     # Y轴正方向偏移
        }

        # 生成随机视角
        imgs, poses, Ks, types,depths = [], [], [], [], []
        num_views = 24
        # 遍历三组基础组合
        for combo in ['left', 'right', 'up']:
            # 获取当前全景的世界坐标偏移
            world_offset = world_positions[combo]
            # 方位角均匀分布，俯仰角正态分布
            azimuths = np.linspace(0, 360, num_views, endpoint=False)
            elevations = np.clip(np.random.normal(0, 30, num_views), -60, 60)
            print(f"Generating views for {combo} with azimuths: {azimuths}, elevations: {elevations}")
            # 生成2个视角
            for i in range(num_views):
                # 生成局部坐标系位姿
                if torch.rand(1) < 0.5:
                    img, K, D, pose = self._generate_perspective_view(base[f"{combo}RGB"], 
                    azimuth=azimuths[i],
                    elevation=elevations[i])
                    depth, K, D, pose = self._generate_perspective_view(base[f"{combo}Depth"], 
                    azimuth=azimuths[i],
                    elevation=elevations[i])
                    proj_type = "perspective"
                    types.append(0)
                else:
                    img, K, D, pose = self._generate_fisheye_view(base[f"{combo}RGB"], 
                    azimuth=azimuths[i],
                    elevation=elevations[i])
                    depth, K, D, pose = self._generate_fisheye_view(base[f"{combo}Depth"], 
                    azimuth=azimuths[i],
                    elevation=elevations[i])                    
                    proj_type = "fisheye"
                    types.append(1)
                
                # 转换为世界坐标系位姿
                world_pose = pose.copy()
                world_pose[:3, 3] += world_offset  # 平移分量叠加世界坐标偏移
                
                # 保存调试信息
                cv2.imwrite(f"results/{combo}_{proj_type}_{len(imgs)}.png", img)
                
                # 转换为张量
                img_tensor = torch.from_numpy(img).permute(2,0,1).float() / 255.0
                K_tensor = torch.from_numpy(K).float()
                pose_tensor = torch.from_numpy(world_pose).float()
                depth_tensor = torch.from_numpy(depth)
                imgs.append(img_tensor)
                poses.append(pose_tensor)
                Ks.append(K_tensor)
                depths.append(depth_tensor)



        # 构建批量数据
        batch = {
            'views': {
                'images': torch.stack(imgs),        # [6,3,H,W]
                'poses': torch.stack(poses),         # [6,4,4]
                'intrinsics': torch.stack(Ks),      # [6,3,3]
                'types': torch.tensor(types),       # [6]
                'depths': torch.stack(depths)            # [6,1,H,W]
            },
            'targets': {
                'depth': torch.from_numpy(base['leftDepth']).unsqueeze(0)  # [1,H,W]
            }
        }
        return batch       
    # def __getitem__(self, idx):
    #     # 加载基础数据
    #     base_item = self.loadItem(idx)
    #     pano_rgbs = {
    #         'left': base_item['leftRGB'],    # [C,H,W] tensor
    #         'right': base_item['rightRGB'],
    #         'up': base_item['upRGB']
    #     }
    #     gt_depth = base_item['leftDepth']    # [1,H,W] 真实深度
        
    #     # 随机生成多视角数据
    #     num_views = 6  # 总视角数（3种组合×各生成2视图）
    #     generated_data = {
    #         'imgs': [],      # 生成的局部视角图像 [num_views, C, h, w]
    #         'poses': [],     # 相机位姿 [num_views, 4, 4]
    #         'Ks': [],        # 内参矩阵 [num_views, 3, 3]
    #         'view_types': [] # 视角类型标签
    #     }
        
    #     # 遍历三种基础视角组合
    #     for combo in ['left', 'right', 'up']:
    #         combined_pano = pano_rgbs[combo]
    #         # 从组合全景生成两种随机视角
    #         for _ in range(num_views):
    #             # 随机选择投影类型 (50%概率)
    #             if np.random.rand() < 0.5:
    #                 view_img, K,dist, pose = self._generate_perspective_view(combined_pano)
    #                 view_type = 'perspective'
    #             else:
    #                 view_img, K,dist, pose = self._generate_fisheye_view(combined_pano)
    #                 view_type = 'fisheye'
                
    #             # 转换数据格式
    #             generated_data['imgs'].append(view_img)
    #             generated_data['poses'].append(torch.from_numpy(pose).float())
    #             generated_data['Ks'].append(torch.from_numpy(K).float())
    #             generated_data['view_types'].append(view_type)
        
    #     # 转换为 numpy 数组批次格式
    #     generated_data['imgs'] = np.stack(generated_data['imgs'], axis=0)   # [6,H,W,3]
    #     generated_data['poses'] = np.stack(generated_data['poses'], axis=0) # [6,4,4]
    #     generated_data['Ks'] = np.stack(generated_data['Ks'], axis=0)       # [6,3,3]

    #     # 通过视差合成全景深度（保持 numpy 处理）
    #     synth_depth = self.generate_synth_depth_np(
    #         generated_data['imgs'], 
    #         generated_data['poses'],
    #         generated_data['Ks']
    #     )  # [H,W]

    #     # 数据增强（直接在 numpy 上操作）
    #     if self.training:
    #         generated_data['imgs'] = self.color_augment_np(generated_data['imgs'])

    #     return {
    #         'input_views': generated_data['imgs'],     # [6,H,W,3] uint8
    #         'view_params': {
    #             'poses': generated_data['poses'],     # [6,4,4]
    #             'Ks': generated_data['Ks'],           # [6,3,3]
    #             'types': np.array(generated_data['view_types'])  # [6]
    #         },
    #         # 'synth_depth': synth_depth,              # [H,W] float32
    #         'gt_depth': gt_depth,                    # [H,W] float32
    #         'pano_rgbs': np.stack([pano_rgbs[k] for k in ['left','right','up']], axis=0)  # [3,H,W,3]
    #     }    

import matplotlib.pyplot as plt

def denormalize_image(tensor):
    """将归一化后的图像张量转换为可显示的numpy数组"""
    # 假设使用ImageNet均值和标准差归一化
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor.cpu() * std + mean


# def visualize_batch(batch_data, batch_id=0, max_views=8, save_path=None):
#     """可视化批次数据（动态多行布局版）"""
#     # 数据解包
#     views = batch_data['views']
#     targets = batch_data['targets']
    
#     # 获取第一个样本
#     sample_idx = 0
#     images = views['images'][sample_idx]  # [N,C,H,W]
#     poses = views['poses'][sample_idx]    # [N,4,4]
#     Ks = views['intrinsics'][sample_idx]   # [N,3,3]
#     types = views['types'][sample_idx]    # [N]
#     depths= views['depths'][sample_idx] 
#     target_depth = targets['depth'][sample_idx]   # [1,H,W]

#     # 计算实际显示数量
#     num_views = min(max_views, len(images))
#     cols = 4  # 每行最多显示4个视图
#     rows = (num_views + cols - 1) // cols  # 计算所需行数

#     # 创建动态调整高度的画布
#     fig = plt.figure(figsize=(20, 5 * rows + 2))  # 动态高度
#     gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], 
#                          left=0.05, right=0.95, wspace=0.15)

#     # --- 左列：动态多行视图 ---
#     if num_views > 0:
#         left_gs = gs[0].subgridspec(rows, cols, hspace=0.4, wspace=0.1)
#         for i in range(num_views):
#             row = i // cols
#             col = i % cols
#             # 每个视图的单元格网格
#             cell_gs = left_gs[row, col].subgridspec(2, 1, height_ratios=[3, 1])
            
#             # 显示图像
#             ax_img = fig.add_subplot(cell_gs[0])
#             img = images[i].permute(1,2,0).numpy()
#             img = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_BGR2RGB)
#             ax_img.imshow(img)
#             ax_img.set_title(f"View {i}\n{'Persp' if types[i].item() == 0 else 'Fish'}",
#                             fontsize=9, pad=2)
#             ax_img.axis('off')
            
#             # 显示参数
#             ax_param = fig.add_subplot(cell_gs[1])
#             param_text = f"K:\n{_matrix_to_str(Ks[i])}\n\nPose:\n{_matrix_to_str(poses[i])}"
#             ax_param.text(0.05, 0.5, param_text, 
#                          fontsize=6, 
#                          fontfamily='monospace',
#                          va='center', 
#                          ha='left',
#                          linespacing=1.5)
#             ax_param.axis('off')

#     # --- 右列：深度图 ---
#     ax_depth = fig.add_subplot(gs[1])
#     depth_np = target_depth.squeeze().numpy()
#     valid_depth = depth_np[depth_np > 0]
#     vmin, vmax = np.percentile(valid_depth, [2, 98]) if len(valid_depth) > 0 else (0, 1)
    
#     # 专业深度图渲染
#     im = ax_depth.imshow(depth_np, cmap='turbo', vmin=vmin, vmax=vmax)
#     ax_depth.set_title(f"Depth Map\n({vmin:.1f}m - {vmax:.1f}m)", 
#                       fontsize=12, pad=12)
    
#     # 科学级colorbar
#     cbar = fig.colorbar(im, ax=ax_depth, fraction=0.15, pad=0.05)
#     cbar.set_label('Depth (m)', fontsize=10, labelpad=5)
#     cbar.ax.tick_params(labelsize=8)

#     # 调整布局
#     plt.subplots_adjust(top=0.9 if rows <=2 else 0.95)  # 动态调整顶部边距

#     # 保存/显示
#     if save_path:
#         os.makedirs(save_path, exist_ok=True)
#         plt.savefig(f"{save_path}/batch_{batch_id}.png", 
#                    bbox_inches='tight', dpi=150)
#         plt.close()
#     else:
#         plt.show()
#     # 显示相机位姿
#     # fig = plt.figure()
#     # ax = fig.add_subplot(111, projection='3d')
#     # for i, pose in enumerate(poses):
#     #     plot_coordinate_system(ax, pose.numpy(), label=f'Cam{i}')
#     # ax.set_xlim(-0.5, 0.5)
#     # ax.set_ylim(-0.5, 0.5)
#     # ax.set_zlim(-0.5, 0.5)
#     # plt.show()
#     visualize_with_pano_centers(poses)

def visualize_batch(batch_data, batch_id=0, max_views=8, save_path=None):
    """可视化批次数据（包含源视图深度图）"""
    # 数据解包
    views = batch_data['views']
    targets = batch_data['targets']
    
    # 获取第一个样本
    sample_idx = 0
    images = views['images'][sample_idx]  # [N,C,H,W]
    poses = views['poses'][sample_idx]    # [N,4,4]
    Ks = views['intrinsics'][sample_idx]   # [N,3,3]
    types = views['types'][sample_idx]    # [N]
    depths = views['depths'][sample_idx]   # 源视图的深度图 [N,1,H,W]
    target_depth = targets['depth'][sample_idx]   # [1,H,W]

    # 计算实际显示数量
    num_views = min(max_views, len(images))
    cols = 4  # 每行最多显示4个视图
    rows = (num_views + cols - 1) // cols  # 计算所需行数

    # 创建动态调整高度的画布
    # 增加高度以容纳源视图深度图
    fig = plt.figure(figsize=(22, 5 * rows + 2 + 3 * rows))  # 动态高度，额外空间用于深度图
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], 
                         left=0.05, right=0.95, wspace=0.15)

    # --- 左列：动态多行视图 ---
    if num_views > 0:
        left_gs = gs[0].subgridspec(rows, cols, hspace=0.4, wspace=0.1)
        for i in range(num_views):
            row = i // cols
            col = i % cols
            # 每个视图的单元格网格 - 三行布局：图像、深度图、参数
            cell_gs = left_gs[row, col].subgridspec(3, 1, height_ratios=[3, 3, 1])
            
            # 显示彩色图像
            ax_img = fig.add_subplot(cell_gs[0])
            img = images[i].permute(1,2,0).numpy()
            img = (img * 255).astype(np.uint8)
            # 检测图像类型（RGB或灰度）
            if img.shape[2] == 3:  # RGB图像
                ax_img.imshow(img)
            elif img.shape[2] == 1:  # 灰度图
                ax_img.imshow(img[:,:,0], cmap='gray')
            ax_img.set_title(f"RGB View {i}\n{'Persp' if types[i].item() == 0 else 'Fish'}",
                            fontsize=9, pad=2)
            ax_img.axis('off')
            
            # 显示源视图深度图
            ax_depth = fig.add_subplot(cell_gs[1])
            view_depth = depths[i].squeeze().numpy()
            
            # 计算合理的深度范围
            valid_view_depth = view_depth[view_depth > 0]
            vmin_depth, vmax_depth = np.percentile(valid_view_depth, [2, 98]) if len(valid_view_depth) > 0 else (0, 1)
            
            # 渲染深度图
            im_depth = ax_depth.imshow(view_depth, cmap='turbo', vmin=vmin_depth, vmax=vmax_depth)
            ax_depth.set_title(f"Depth for View {i}\n({vmin_depth:.1f}m - {vmax_depth:.1f}m)",
                             fontsize=9, pad=2)
            ax_depth.axis('off')
            
            # 显示参数
            ax_param = fig.add_subplot(cell_gs[2])
            param_text = f"K:\n{_matrix_to_str(Ks[i])}\n\nPose:\n{_matrix_to_str(poses[i])}"
            ax_param.text(0.05, 0.5, param_text, 
                         fontsize=6, 
                         fontfamily='monospace',
                         va='center', 
                         ha='left',
                         linespacing=1.5)
            ax_param.axis('off')

    # --- 右列：目标深度图 ---
    ax_depth_target = fig.add_subplot(gs[1])
    depth_np = target_depth.squeeze().numpy()
    valid_depth = depth_np[depth_np > 0]
    vmin_target, vmax_target = np.percentile(valid_depth, [2, 98]) if len(valid_depth) > 0 else (0, 1)
    
    # 专业深度图渲染
    im_target = ax_depth_target.imshow(depth_np, cmap='turbo', vmin=vmin_target, vmax=vmax_target)
    ax_depth_target.set_title(f"Target Depth Map\n({vmin_target:.1f}m - {vmax_target:.1f}m)", 
                      fontsize=12, pad=12)
    
    # 科学级colorbar
    cbar = fig.colorbar(im_target, ax=ax_depth_target, fraction=0.15, pad=0.05)
    cbar.set_label('Depth (m)', fontsize=10, labelpad=5)
    cbar.ax.tick_params(labelsize=8)

    # 调整布局
    plt.subplots_adjust(top=0.92)  # 调整顶部边距

    # 保存/显示
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(f"{save_path}/batch_{batch_id}.png", 
                   bbox_inches='tight', dpi=150)
        plt.close()
    else:
        plt.show()
    
    # 显示相机位姿
    # visualize_with_pano_centers(poses)

def _get_cam_type(type_code):
    """将类型代码转换为可读名称"""
    return 'Perspective' if type_code == 0 else 'Fisheye'

def _matrix_to_str(matrix_tensor):
    """将矩阵张量转换为格式化字符串"""
    return '\n'.join([' '.join([f"{x:.2f}" for x in row.cpu().numpy()]) 
                    for row in matrix_tensor])

def plot_coordinate_system(ax, pose, color='r', label='', scale=0.1):
    """绘制带标签的坐标系"""
    origin = pose[:3, 3]
    R = pose[:3, :3]
    # 绘制坐标轴
    ax.quiver(*origin, *R[:,0]*scale, color=color, lw=2)
    ax.quiver(*origin, *R[:,1]*scale, color=color, lw=2)
    ax.quiver(*origin, *R[:,2]*scale, color=color, lw=2)
    # 添加文字标签
    ax.text(*origin, label, color=color, fontsize=10)

def visualize_with_pano_centers(poses):
    """包含全景中心的可视化"""
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 定义各全景中心的世界坐标
    pano_centers = {
        'left': np.array([0.0, 0.0, 0.0]),
        'right': np.array([0.26, 0.0, 0.0]),
        'up': np.array([0.0, 0.26, 0.0])
    }
    
    # 绘制全景中心点
    colors = {'left':'red', 'right':'blue', 'up':'green'}
    for name, pos in pano_centers.items():
        ax.scatter(*pos, s=100, c=colors[name], label=name)
        # 绘制局部坐标系 (假设全景坐标系与world对齐)
        identity_pose = np.eye(4)
        identity_pose[:3,3] = pos
        plot_coordinate_system(ax, identity_pose, color=colors[name], label=f'{name}_pano')

    # 绘制相机位姿
    for i, pose in enumerate(poses):
        plot_coordinate_system(ax, pose.numpy(), color='purple', label=f'Cam{i}')

    # 设置坐标轴
    ax.set_xlabel('X')
    ax.set_ylabel('Y') 
    ax.set_zlabel('Z')
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(-0.5, 0.5)
    ax.legend()
    plt.show()
if __name__ == "__main__":
    test_data = Dataset3D60('splits/3dv19/test.txt', " ", 'tc', [512, 256])
    test_data_iterator = torch.utils.data.DataLoader(test_data, batch_size=1,\
        num_workers=0 , pin_memory=False, shuffle=False)         
    for test_batch_id, test_batch in enumerate(test_data_iterator):
        # 仅可视化前3个批次
        if test_batch_id >= 10:
            break
            
        # 执行可视化
        visualize_batch(test_batch, 
                    batch_id=test_batch_id,
                    save_path="./dataset_samples",
                    max_views=24)  # 根据实际视图数量调整
        
        # 打印设备信息
        print(f"Batch {test_batch_id} device summary:")
        print(f"Views images shape: {test_batch['views']['images'].shape}")
        print(f"Depth map shape: {test_batch['targets']['depth'].shape}")
        print(f"On device: {test_batch['views']['images'].device}")
        print("="*50)
