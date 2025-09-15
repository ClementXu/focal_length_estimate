import cv2
import numpy as np
import math
import random
import csv
from numpy.random import uniform
from scipy.stats import truncnorm
from math import pi
import torch
import torch.nn.functional as F
class DataTransformation():

    def __init__(self):
        self.degree = 4
        self.polynomial_coefficients = [0.4,0.4,0.4,0.4]
    def sample_homography(self,shape, config=None, device='cpu'):

        default_config = {'perspective':True, 'scaling':True, 'rotation':True, 'translation':True,
        'n_scales':5, 'n_angles':25, 'scaling_amplitude':0.2, 'perspective_amplitude_x':0.1,
        'perspective_amplitude_y':0.1, 'patch_ratio':0.5, 'max_angle':pi / 2,
        'allow_artifacts': False, 'translation_overflow': 0.}

        config = default_config

        std_trunc = 2

        # Corners of the input patch
        margin = (1 - config['patch_ratio']) / 2
        pts1 = margin + np.array([[0, 0],
                                [0, config['patch_ratio']],
                                [config['patch_ratio'], config['patch_ratio']],
                                [config['patch_ratio'], 0]])
        pts2 = pts1.copy()

        # Random perspective and affine perturbations
        if config['perspective']:
            if not config['allow_artifacts']:
                perspective_amplitude_x = min(config['perspective_amplitude_x'], margin)
                perspective_amplitude_y = min(config['perspective_amplitude_y'], margin)
            else:
                perspective_amplitude_x = config['perspective_amplitude_x']
                perspective_amplitude_y = config['perspective_amplitude_y']
            
            tnorm_y = truncnorm(-2, 2, loc=0, scale=perspective_amplitude_y/2)
            tnorm_x = truncnorm(-2, 2, loc=0, scale=perspective_amplitude_x/2)
            perspective_displacement = tnorm_y.rvs(1)
            h_displacement_left = tnorm_x.rvs(1)
            h_displacement_right = tnorm_x.rvs(1)
            pts2 += np.array([[h_displacement_left, perspective_displacement],
                            [h_displacement_left, -perspective_displacement],
                            [h_displacement_right, perspective_displacement],
                            [h_displacement_right, -perspective_displacement]]).squeeze()

        # Random scaling
        # sample several scales, check collision with borders, randomly pick a valid one
        if config['scaling']:
            mu, sigma = 1, config['scaling_amplitude']/2
            lower, upper = mu - 2 * sigma, mu + 2 * sigma
            tnorm_s = truncnorm((lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma)
            scales = tnorm_s.rvs(config['n_scales'])
            #scales = np.random.uniform(0.8, 2, config['n_scales'])
            scales = np.concatenate((np.array([1]), scales), axis=0)

            center = np.mean(pts2, axis=0, keepdims=True)
            scaled = (pts2 - center)[np.newaxis, :, :] * scales[:, np.newaxis, np.newaxis] + center
            if config['allow_artifacts']:
                valid = np.arange(config['n_scales'])  # all scales are valid except scale=1
            else:
                valid = (scaled >= 0.) * (scaled < 1.)
                valid = valid.prod(axis=1).prod(axis=1)
                valid = np.where(valid)[0]
            idx = valid[np.random.randint(valid.shape[0], size=1)].squeeze().astype(int)
            pts2 = scaled[idx,:,:]

        # Random translation
        if config['translation']:
            t_min, t_max = np.min(pts2, axis=0), np.min(1 - pts2, axis=0)
            if config['allow_artifacts']:
                t_min += config['translation_overflow']
                t_max += config['translation_overflow']
            pts2 += np.array([uniform(-t_min[0], t_max[0],1), uniform(-t_min[1], t_max[1], 1)]).T

        # Random rotation
        # sample several rotations, check collision with borders, randomly pick a valid one
        if config['rotation']:
            angles = np.linspace(-config['max_angle'], config['max_angle'], num=config['n_angles'])
            angles = np.concatenate((np.array([0.]),angles), axis=0)  # in case no rotation is valid
            center = np.mean(pts2, axis=0, keepdims=True)
            rot_mat = np.reshape(np.stack([np.cos(angles), -np.sin(angles), np.sin(angles),
                                        np.cos(angles)], axis=1), [-1, 2, 2])
            rotated = np.matmul( (pts2 - center)[np.newaxis,:,:], rot_mat) + center

            if config['allow_artifacts']:
                valid = np.arange(config['n_angles'])  # all scales are valid except scale=1
            else:
                valid = (rotated >= 0.) * (rotated < 1.)
                valid = valid.prod(axis=1).prod(axis=1)
                valid = np.where(valid)[0]
            idx = valid[np.random.randint(valid.shape[0], size=1)].squeeze().astype(int)
            pts2 = rotated[idx,:,:]

        # Rescale to actual size
        shape = np.array(shape[::-1])  # different convention [y, x]
        pts1 *= shape[np.newaxis,:]
        pts2 *= shape[np.newaxis,:]

        # this homography is the same with tf version and this line
        homography = cv2.getPerspectiveTransform(np.float32(pts1), np.float32(pts2))
        # homography = torch.tensor(homography,device=device, dtype=torch.float32).unsqueeze(dim=0)
        ## equals to the following 3 lines
        # pts1 = torch.tensor(pts1[np.newaxis,:], device=device, dtype=torch.float32)
        # pts2 = torch.tensor(pts2[np.newaxis,:], device=device, dtype=torch.float32)
        # homography0 = kornia.get_perspective_transform(pts1, pts2)

        #TODO: comment the follwing line if you want same result as tf version
        # since if we use homography directly ofr opencv function, for example warpPerspective
        # the result we get is different from tf version. In order to get a same result, we have to
        # apply inverse operation,like this
        #homography = np.linalg.inv(homography)
        # homography = torch.inverse(homography)#inverse here to be consistent with tf version
        #debug
        #homography = torch.eye(3,device=device).unsqueeze(dim=0)
        return homography#[1,3,3]
    def random_homography_transform(self,image):
        h, w = image.shape[:2]

        # # 生成原始图像的四个随机点
        # src_points = np.array([[random.uniform(0, w), random.uniform(0, h)] for _ in range(4)], dtype=np.float32)

        # # 生成目标图像中的四个点 (这里随机选取但保持一些结构)
        # dst_points = np.array([[random.uniform(0, w), random.uniform(0, h)] for _ in range(4)], dtype=np.float32)

        # # 计算单应性矩阵
        # H, _ = cv2.findHomography(src_points, dst_points)
        H=self.sample_homography(shape=[h, w])
        # 应用单应性变换
        transformed_image = cv2.warpPerspective(image, H, (w, h))

        return H, transformed_image
    def sample_kannala_brandt_params(self):
        k1 = np.random.uniform(-0.15, 0.1)
        k2 = np.random.uniform(-0.05, 0.05)
        k3 = np.random.uniform(-0.02, 0.02)
        k4 = np.random.uniform(-0.005, 0.0055)
        return k1, k2, k3, k4
    """    KBPolynomialProjection
    将一个鱼眼图像上的点用KB多项式投影模型映射到单位球面
    """
    def KBPolynomialProjection(self, x, y, r):
            # 定义KB多项式的系数
            k1 = -0.20278933896605422
            k2 = 0.08288339931995303
            k3 = -0.06689834182401695
            k4 = 0.023465066104937603
            # k1_top = 1e-2
            # k1_down = 1e-4

            # k2_top = 1e-5
            # k2_down = 1e-7

            # k3_top = 1e-9
            # k3_down = 1e-11

            # k4_top = 1e-13
            # k4_down = 1e-17
            # k1 = random.uniform(k1_down, k1_top)
            # k2 = random.uniform(k2_down, k2_top)
            # k3 = random.uniform(k3_down, k3_top)
            # k4 = random.uniform(k4_down, k4_top)
            coefficients = [k1, k2, k3, k4]

            # 极坐标角 alpha
            alpha = math.atan2(y, x)

            # 计算输入图像的径向距离 r_coords
            r_coords = np.sqrt(x ** 2 + y ** 2)

            # 计算最大视角 theta_max (通常是鱼眼镜头的半视场角)
            theta_max = math.pi / 2

            # 计算 theta_d，根据给定的 KB 多项式系数
            theta_d = theta_max * (1 + np.dot(np.power(theta_max, 2 * np.arange(1, self.degree + 1)), coefficients))

            # 计算焦距 f
            f = r / theta_d

            # 计算输入图像的极坐标角度 theta
            theta = r_coords/f
            r_proj = f*math.tan(theta)

            # 将极坐标转换为笛卡尔坐标
            x_proj = r_proj * np.cos(alpha)
            y_proj = r_proj * np.sin(alpha)

            # 处理图像中线处的错位
            new_x = abs(x_proj) if x > 0 else -abs(x_proj)
            new_y = abs(y_proj) if y > 0 else -abs(y_proj)

            
            return new_x, new_y
    
    """    KBPolynomialProjection_vector
    将一个鱼眼图像上的点用KB多项式投影模型映射到单位球面,支持批量处理
    """
    def KBPolynomialProjection_vector(self, x, y, r):
            # 定义KB多项式的系数
            k1 = -0.20278933896605422
            k2 = 0.08288339931995303
            k3 = -0.06689834182401695
            k4 = 0.023465066104937603
            degree = self.degree
            # k1_top = 1e-2
            # k1_down = 1e-4

            # k2_top = 1e-5
            # k2_down = 1e-7

            # k3_top = 1e-9
            # k3_down = 1e-11

            # k4_top = 1e-13
            # k4_down = 1e-17
            # k1 = random.uniform(k1_down, k1_top)
            # k2 = random.uniform(k2_down, k2_top)
            # k3 = random.uniform(k3_down, k3_top)
            # k4 = random.uniform(k4_down, k4_top)
            # k1 = 1e-4
            # k2 = 1e-7
            # k3 = 1e-9
            # k4 = 1e-17
            # k1 = np.random.uniform(-0.2, -0.08)
            # k2 = np.random.uniform(0.01, 0.08)
            # k3 = np.random.uniform(-0.04, 0.002)
            # k4 = np.random.uniform(0.0, 1e-4)
            coefficients = [k1, k2, k3, k4]

            # 极坐标角 alpha
            alpha = np.arctan2(y, x)

            # 计算输入图像的径向距离 r_coords
            r_coords = np.sqrt(x ** 2 + y ** 2)

            # 计算最大视角 theta_max (通常是鱼眼镜头的半视场角)
            theta_max = np.pi / 2

            # 计算 theta_d，根据给定的 KB 多项式系数
            powers = np.power(theta_max, 2 * np.arange(1, degree + 1))
            theta_d = theta_max * (1 + np.dot(powers, [k1, k2, k3, k4]))

            # 计算焦距 f
            f = r / theta_d

            # 计算输入图像的极坐标角度 theta
            theta = r_coords / f
            r_proj = f * np.tan(theta)

            # 将极坐标转换为笛卡尔坐标
            x_proj = r_proj * np.cos(alpha)
            y_proj = r_proj * np.sin(alpha)

            # 处理图像中线处的错位
            new_x = np.where(x > 0, np.abs(x_proj), -np.abs(x_proj))
            new_y = np.where(y > 0, np.abs(y_proj), -np.abs(y_proj))

            return new_x, new_y

    """
    EquisolidProjection
    将一个鱼眼图像上的点用等立体角投影模型映射到单位球面
    参数：
        x,y: 输入参数，畸变图像上的点的坐标
        new_x, new_y : 输出参数，单位球面上点的坐标
        theta_max: 鱼眼镜头视场角
        r: 制作的鱼眼图像半径
    """
    def EquisolidProjection(self,x, y, r):
        # 鱼眼镜头半视场角
        theta_max = math.pi / 2
        
        # 极坐标角 alpha
        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)
        
        # 计算焦距 f
        f = r /(2*math.sin(theta_max/2))
        
        # 计算 theta
        l = math.sqrt(x * x + y * y)
        # theta = l / f
        theta = 2 * math.asin(l / (2*f))
        
        # 计算 d
        d = f * math.tan(theta)
        
        # 计算新的坐标
        tx = d * math.cos(alpha)
        ty = d * math.sin(alpha)
        
        new_x = 0
        new_y = 0
        
        # 处理图像中线处的错位
        if x > 0:
            new_x = abs(tx)
        elif x < 0:
            new_x = -abs(tx)
        
        if y > 0:
            new_y = abs(ty)
        elif y < 0:
            new_y = -abs(ty)
        
        return new_x, new_y

    def EquisolidProjection_vector(self, x, y, r):
        theta_max = np.pi / 2
        alpha = np.arctan2(y, x)
        f = r / (2 * np.sin(theta_max / 2))
        l = np.sqrt(x ** 2 + y ** 2)
        theta = 2 * np.arcsin(l / (2 * f))
        d = f * np.tan(theta)
        tx = d * np.cos(alpha)
        ty = d * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    """
    OrthographicProjection
    将一个鱼眼图像上的点用正交投影模型映射到单位球面(需要重新推算)
    参数：
        x,y: 输入参数，畸变图像上的点的坐标
        new_x, new_y : 输出参数，单位球面上点的坐标
        theta_max: 鱼眼镜头视场角
        r: 制作的鱼眼图像半径
    """
    def OrthoGraphicProjection(self,x, y, r):
        # 鱼眼镜头半视场角
        theta_max = math.pi / 2
        
        # 极坐标角 alpha
        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)
        
        # 计算焦距 f
        f = r / math.sin(theta_max)
        
        # 计算 theta
        l = math.sqrt(x * x + y * y)
        # theta = l / f
        theta = math.asin(l  / f)
        
        # 计算 d
        d = f * math.tan(theta)
        
        # 计算新的坐标
        tx = d * math.cos(alpha)
        ty = d * math.sin(alpha)
        
        new_x = 0
        new_y = 0
        
        # 处理图像中线处的错位
        if x > 0:
            new_x = abs(tx)
        elif x < 0:
            new_x = -abs(tx)
        
        if y > 0:
            new_y = abs(ty)
        elif y < 0:
            new_y = -abs(ty)
        
        return new_x, new_y
    def OrthoGraphicProjection_vector(self, x, y, r):
        theta_max = np.pi / 2
        alpha = np.arctan2(y, x)
        f = r / np.sin(theta_max)
        l = np.sqrt(x ** 2 + y ** 2)
        theta = np.arcsin(l / f)
        d = f * np.tan(theta)
        tx = d * np.cos(alpha)
        ty = d * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y
    """
    StereoGraphicProjection
    将一个鱼眼图像上的点用等立体角模型映射到单位球面(需要重新推算)
    参数：
        x,y: 输入参数，畸变图像上的点的坐标
        new_x, new_y : 输出参数，单位球面上点的坐标
        theta_max: 鱼眼镜头视场角
        r: 制作的鱼眼图像半径
    """
    def StereoGraphicProjection(self,x, y, r):
        # 鱼眼镜头半视场角
        theta_max = math.pi / 2
        
        # 极坐标角 alpha
        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)
        
        # 计算焦距 f
        f = r / (2*math.tan(theta_max/2))
        
        # 计算 theta
        l = math.sqrt(x * x + y * y)
        # theta = l / f
        theta = 2 * math.atan2(l ,(2*f))
        
        # 计算 d
        d = f * math.tan(theta)
        
        # 计算新的坐标
        tx = d * math.cos(alpha)
        ty = d * math.sin(alpha)
        
        new_x = 0
        new_y = 0
        
        # 处理图像中线处的错位
        if x > 0:
            new_x = abs(tx)
        elif x < 0:
            new_x = -abs(tx)
        
        if y > 0:
            new_y = abs(ty)
        elif y < 0:
            new_y = -abs(ty)
        
        return new_x, new_y

    def StereoGraphicProjection_vector(self, x, y, r):
        theta_max = np.pi / 2
        alpha = np.arctan2(y, x)
        f = r / (2 * np.tan(theta_max / 2))
        l = np.sqrt(x ** 2 + y ** 2)
        theta = 2 * np.arctan2(l, 2 * f)
        d = f * np.tan(theta)
        tx = d * np.cos(alpha)
        ty = d * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    """
    EquidistantPointMap
    将一个鱼眼图像上的点用等距模型映射到单位球面
    参数：
        x,y: 输入参数，畸变图像上的点的坐标
        new_x, new_y : 输出参数，单位球面上点的坐标
        theta_max: 鱼眼镜头视场角
        r: 制作的鱼眼图像半径
    """
    def EquidistantPointMap(self,x, y, r):
        # 鱼眼镜头半视场角
        theta_max = math.pi / 2
        
        # 极坐标角alpha
        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)
        
        # 用等距投影的方式计算焦距f
        f = r / theta_max
        
        # 鱼眼图映射到单位圆（theta = r/f，单位圆r=1）
        l = math.sqrt(x * x + y * y)
        theta = l / f
        
        # 计算d 单位圆映射到原图
        d = f * math.tan(theta)
        
        # 计算新的坐标
        tx = d * math.cos(alpha)
        ty = d * math.sin(alpha)
        
        new_x = 0
        new_y = 0
        
        # 处理图像中线处的错位
        if x > 0:
            new_x = abs(tx)
        elif x < 0:
            new_x = -abs(tx)
        
        if y > 0:
            new_y = abs(ty)
        elif y < 0:
            new_y = -abs(ty)
        
        return new_x, new_y

    def EquidistantPointMap_vector(self, x, y, r):
        theta_max = np.pi / 2
        alpha = np.arctan2(y, x)
        f = r / theta_max
        l = np.sqrt(x ** 2 + y ** 2)
        theta = l / f
        d = f * np.tan(theta)
        tx = d * np.cos(alpha)
        ty = d * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y


    """
    生成从原图像到鱼眼图像的坐标的映射矩阵mapx mapy  
    参数：
        r: 圆半径，鱼眼图像半径
    """
    def RectifyMap(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new  # 映射图像的宽度
        s = height_original / width_original  # 图像高和宽的比例

        # 计算图像的高 & 中心点x、y坐标
        height = int(width * s)
        center_x, center_y = width // 2, height // 2

        # 创建mapx, mapy，均为32位浮点
        mapx = np.zeros((height, width), dtype=np.float32)
        mapy = np.zeros((height, width), dtype=np.float32)
        # with open("RectifyMap.cvs", mode='w', newline='') as file:
        #     self.writer = csv.writer(file)
        #     # 写入表头
        #     self.writer.writerow(["i", "j", "x", "y"," nx", "ny"])
        for i in range(height):
            # 像素确定
            y = center_y - i
            for j in range(width):
                x = j - center_x
                nx, ny = -1, -1
                # 鱼眼图像上圆形区域外边不填充图像像素
                # 圆形区域内调用PointMap利用等距模型将畸变图像上的点映射到单位球面
                if math.sqrt(x * x + y * y) < r:
                    nx, ny = projection(x, y, r)
                mapx[i, j] = nx
                mapy[i, j] = ny
                    # self.writer.writerow([i,j,x, y, nx, ny])
        return mapx, mapy
    """
    生成从原图像到鱼眼图像的坐标的映射矩阵mapx mapy,批量处理  
    参数：
    """    
    def RectifyMap_vector(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new
        s = height_original / width_original
        height = int(width * s)
        center_x, center_y = width // 2, height // 2

        # 生成网格
        jj, ii = np.meshgrid(np.arange(width), np.arange(height))
        x = jj - center_x
        y = center_y - ii

        # 只处理圆内
        mask = np.sqrt(x ** 2 + y ** 2) < r
        nx = np.full_like(x, -1, dtype=np.float32)
        ny = np.full_like(y, -1, dtype=np.float32)
        idx = np.where(mask)
        nx[idx], ny[idx] = projection(x[idx], y[idx], r)

        return nx.astype(np.float32), ny.astype(np.float32)
    
    """    生成从原图像到鱼眼图像的坐标的映射矩阵mapx mapy,结果可以使用OpenCV的cv2.remap重映射生成新图
    参数：
        projection: 投影函数
        r: 圆半径，鱼眼图像半径
        width_new: 映射图像的宽度
        height_original: 原始图像的高度
        width_original: 原始图像的宽度
    """
    def RectifyMap_cv(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new  # 映射图像的宽度
        s = height_original / width_original  # 高宽比

        # 计算新图像的高度及中心坐标
        height = int(width * s)
        center_x, center_y = width // 2, height // 2
        c_x, c_y = width_original // 2, height_original // 2
        # 创建 mapx 和 mapy，均为32位浮点
        mapx = np.zeros((height, width), dtype=np.float32)
        mapy = np.zeros((height, width), dtype=np.float32)

        for i in range(height):
            # 像素确定
            y = center_y - i
            for j in range(width):
                x = j - center_x
                nx, ny = -1, -1
                # 鱼眼图像上圆形区域外边不填充图像像素
                # 圆形区域内调用PointMap利用等距模型将畸变图像上的点映射到单位球面
                if math.sqrt(x * x + y * y) < r:
                    nx, ny = projection(x, y, r)
                    nx=nx+c_x
                    ny=c_y-ny
                mapx[i, j] = nx 
                mapy[i, j] = ny


        return mapx, mapy

    def RectifyMap_vector_cv(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new
        s = height_original / width_original
        height = int(width * s)
        center_x, center_y = width // 2, height // 2
        c_x, c_y = width_original // 2, height_original // 2

        # 生成网格
        jj, ii = np.meshgrid(np.arange(width), np.arange(height))
        x = jj - center_x
        y = center_y - ii

        # 只处理圆内
        mask = np.sqrt(x ** 2 + y ** 2) < r
        nx = np.full_like(x, -1, dtype=np.float32)
        ny = np.full_like(y, -1, dtype=np.float32)

        # 投影变换（批量处理）
        nx[mask], ny[mask] = projection(x[mask], y[mask], r)
        nx[mask] = nx[mask] + c_x
        ny[mask] = c_y - ny[mask]

        return nx.astype(np.float32), ny.astype(np.float32)

    """
    生成从鱼眼图像到原图像的坐标的映射矩阵mapx mapy
    """
    def RectifyMap2(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new  # 目标图像的宽度
        s = height_original / width_original  # 原始图像的宽高比

        # 计算新图像的高度和中心坐标
        height = int(width * s)
        center_x, center_y = width // 2, height // 2

        # 创建 mapx 和 mapy 数组用于坐标映射（32 位浮点数）
        mapx = np.zeros((height, width), dtype=np.float32)
        mapy = np.zeros((height, width), dtype=np.float32)
        # with open("RectifyMap2.cvs", mode='w', newline='') as file:
        #     self.writer = csv.writer(file)
        #     # 写入表头
        #     self.writer.writerow(["i", "j", "x", "y"," nx", "ny"])
        for i in range(height):
            # 调整 y 坐标相对于中心
            y = center_y - i
            for j in range(width):
                # 调整 x 坐标相对于中心
                x = j - center_x
                nx, ny = -1, -1
                
                # 仅映射鱼眼圆形区域内的点
                # if math.sqrt(x * x + y * y) < r:
                    # 调用投影函数将鱼眼坐标映射到针孔坐标
                nx, ny = projection(x, y, r)

                # 确保投影点在原始图像边界内
                # if 0 <= nx < width_original and 0 <= ny < height_original:
                mapx[i, j] = nx
                mapy[i, j] = ny
                # else:
                #     mapx[i, j] = -1  # 设置超出边界的无效值
                #     mapy[i, j] = -1
                    # self.writer.writerow([i,j,x, y, nx, ny])
        return mapx, mapy
    """
    生成从鱼眼图像到原图像的坐标的映射矩阵mapx mapy,结果可以使用OpenCV的cv2.remap重映射生成新图
    """
    def RectifyMap2_cv(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new  # 目标图像的宽度
        s = height_original / width_original  # 原始图像的宽高比

        # 计算新图像的高度和中心坐标
        height = int(width * s)
        center_x, center_y = width // 2, height // 2

        # 创建 mapx 和 mapy 数组用于坐标映射（32 位浮点数）
        mapx = np.zeros((height, width), dtype=np.float32)
        mapy = np.zeros((height, width), dtype=np.float32)
        # with open("RectifyMap2.cvs", mode='w', newline='') as file:
        #     self.writer = csv.writer(file)
        #     # 写入表头
        #     self.writer.writerow(["i", "j", "x", "y"," nx", "ny"])
        for i in range(height):
            # 调整 y 坐标相对于中心
            y = center_y - i
            for j in range(width):
                # 调整 x 坐标相对于中心
                x = j - center_x
                nx, ny = -1, -1
                
                # 仅映射鱼眼圆形区域内的点
                # if math.sqrt(x * x + y * y) < r:
                    # 调用投影函数将鱼眼坐标映射到针孔坐标
                nx, ny = projection(x, y, r)

                # 确保投影点在原始图像边界内
                # if 0 <= nx < width_original and 0 <= ny < height_original:
                mapx[i, j] = nx+center_x
                mapy[i, j] = center_y-ny
                # else:
                #     mapx[i, j] = -1  # 设置超出边界的无效值
                #     mapy[i, j] = -1
                    # self.writer.writerow([i,j,x, y, nx, ny])
        return mapx, mapy

    def RectifyMap2_vector_cv(self, projection, r, width_new=1224, height_original=480, width_original=720):
        width = width_new  # 目标图像的宽度
        s = height_original / width_original  # 原始图像的宽高比
        height = int(width * s)
        center_x, center_y = width // 2, height // 2

        # 生成网格
        jj, ii = np.meshgrid(np.arange(width), np.arange(height))
        x = jj - center_x
        y = center_y - ii

        # 投影变换（批量处理）
        nx, ny = projection(x, y, r)
        mapx = nx + center_x
        mapy = center_y - ny

        return mapx.astype(np.float32), mapy.astype(np.float32)

    """
    矫正图像
    参数：
        undistort_image: 待矫正的图像
        distort_image: 输出矫正后的图像
        mapx: X 坐标的映射矩阵
        mapy: Y 坐标的映射矩阵
    """
    def UndisImage(self,undistort_image, mapx, mapy):
        assert mapx.shape == mapy.shape
        # 变换前图像高宽&中心位置
        height, width = undistort_image.shape[:2]
        cx, cy = width / 2, height / 2

        # 变换后图像高宽&中心位置
        distort_height, distort_width = mapx.shape[:2]
        center_x, center_y = distort_width / 2, distort_height / 2
        # 创建输出图像
        if(len(undistort_image.shape)<=2):
            distort_image = np.zeros((distort_height, distort_width), dtype=undistort_image.dtype)
        else:
            distort_image = np.zeros((distort_height, distort_width, undistort_image.shape[2]), dtype=undistort_image.dtype)
        # cv2.imwrite("distort_image.jpg", distort_image)
        # 遍历映射矩阵
        for i in range(distort_height):
            for j in range(distort_width):
                # 计算对应的原图像坐标
                x = int(mapx[i, j] + cx)
                y = int(cy - mapy[i, j])
        
                # 鱼眼图圆形外不填充像素
                if ((x - cx == -1) and (cy - y == -1)):
                    continue
                
                # 如果坐标超出原图像范围，则不填充像素
                if x < 0 or x >= width or y < 0 or y >= height:
                    continue

                # 填充像素
                distort_image[i, j] = undistort_image[y, x]

        # distort_image = cv2.resize(distort_image, (256, 256))
        return distort_image
    

    def RedistortImage(self, distort_image, mapx, mapy):
        assert mapx.shape == mapy.shape
        # 变换后图像高宽&中心位置
        distort_height, distort_width = distort_image.shape[:2]
        cx, cy = distort_width / 2, distort_height / 2
        # 变换前图像高宽&中心位置
        undistort_height, undistort_width = mapx.shape[:2]
        # cx, cy = undistort_width / 2, undistort_height / 2

        # 创建输出图像
        if len(distort_image.shape) <= 2:
            undistort_image = np.zeros((undistort_height, undistort_width), dtype=distort_image.dtype)
        else:
            undistort_image = np.zeros((undistort_height, undistort_width, distort_image.shape[2]), dtype=distort_image.dtype)
        # with open("RedistortImage.cvs", mode='w', newline='') as file:
        #     self.writer = csv.writer(file)
        #     # 写入表头
        #     self.writer.writerow(["Original X", "Original Y", "Projected X", "Projected Y"])
        # 遍历无畸变图像的每个像素
        for i in range(undistort_height):
            for j in range(undistort_width):
                # 从无畸变坐标变换到畸变图像坐标
                x = int(mapx[i, j] + cx)
                y = int(cy - mapy[i, j])

                # 检查是否在畸变图像范围内
                if 0 <= x < distort_width and 0 <= y < distort_height:
                    # 从畸变图像中获取像素值
                    undistort_image[i, j] = distort_image[y, x]
                        # self.writer.writerow([mapx[i, j],mapy[i, j],i,j,x, y])

        return undistort_image
    
    def RedistortImage_tensor(self, distort_image, mapx, mapy):
        assert mapx.shape == mapy.shape
        # 变换后图像高宽&中心位置
        distort_height, distort_width = distort_image.shape[2:4] 
        cx, cy = distort_width / 2, distort_height / 2
        # 变换前图像高宽&中心位置
        undistort_height, undistort_width = mapx.shape[:2]
        # cx, cy = undistort_width / 2, undistort_height / 2

        # 创建输出图像
        if len(distort_image.shape) <= 2:
            undistort_image = torch.zeros((undistort_height, undistort_width), dtype=distort_image.dtype)
        else:
            undistort_image = torch.zeros((undistort_height, undistort_width, distort_image.shape[0]), dtype=distort_image.dtype)
        # with open("RedistortImage.cvs", mode='w', newline='') as file:
        #     self.writer = csv.writer(file)
        #     # 写入表头
        #     self.writer.writerow(["Original X", "Original Y", "Projected X", "Projected Y"])
        # 遍历无畸变图像的每个像素
        for i in range(undistort_height):
            for j in range(undistort_width):
                # 从无畸变坐标变换到畸变图像坐标
                x = int(mapx[i, j] + cx)
                y = int(cy - mapy[i, j])

                # 检查是否在畸变图像范围内
                if 0 <= x < distort_width and 0 <= y < distort_height:
                    # 从畸变图像中获取像素值
                    undistort_image[i, j] = distort_image[:,:,y, x]
                    # self.writer.writerow([mapx[i, j],mapy[i, j],i,j,x, y])

        return undistort_image
    
    def UndisImage_tensor(self, undistort_image, mapx, mapy):
        assert mapx.shape == mapy.shape
        H, W = undistort_image.shape[2:4]
        # undistort_image = F.interpolate(undistort_image, size=(H*2, W*2), mode='bilinear', align_corners=False)
        # 变换前图像高宽&中心位置
        height, width = undistort_image.shape[2:4]  # 假设形状为 (C, H, W) 或 (H, W)
        cx, cy = width / 2, height / 2

        # 变换后图像高宽&中心位置
        distort_height, distort_width = mapx.shape[:2]
        center_x, center_y = distort_width / 2, distort_height / 2

        # 创建输出图像
        if len(undistort_image.shape) == 2:  # 灰度图
            distort_image = torch.zeros((distort_height, distort_width), dtype=undistort_image.dtype)
        else:  # 彩色图
            distort_image = torch.zeros((distort_height, distort_width, undistort_image.shape[0]), dtype=undistort_image.dtype)

        # 遍历映射矩阵
        for i in range(distort_height):
            for j in range(distort_width):
                # 计算对应的原图像坐标
                x = int(mapx[i, j] + cx)
                y = int(cy - mapy[i, j])

                # 鱼眼图圆形外不填充像素
                if (x - cx == -1) and (cy - y == -1):
                    continue

                # 如果坐标超出原图像范围，则不填充像素
                if x < 0 or x >= width or y < 0 or y >= height:
                    continue

                # 填充像素
                distort_image[i, j] = undistort_image[:,:,y, x]


        return distort_image

    """
    用于 Label 转换的坐标变换(EquidistantPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def LabelPoint(self,x, y, r):
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x * x + y * y)

        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)

        f = r / theta_max
        l = f * math.atan2(d, f)
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)

        return new_x, new_y


    """
    用于 Label 转换的坐标变换(EquidistantPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def InverseEquidistantPointMap(self,x, y, r):
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x * x + y * y)

        if x == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y, x)

        f = r / theta_max
        l = f * math.atan2(d, f)
        tx = l * math.cos(alpha)
        ty = l * math.sin(alpha)
        new_x = tx
        new_y = ty
        # 处理图像中线处的错位
        if x > 0:
            new_x = abs(tx)
        elif x < 0:
            new_x = -abs(tx)
        
        if y > 0:
            new_y = abs(ty)
        elif y < 0:
            new_y = -abs(ty)
        return new_x, new_y

    def InverseEquidistantPointMap_vector(self, x, y, r):
        theta_max = np.pi / 2  # 鱼眼镜头半视场角
        d = np.sqrt(x ** 2 + y ** 2)
        alpha = np.arctan2(y, x)
        f = r / theta_max
        l = f * np.arctan2(d, f)
        tx = l * np.cos(alpha)
        ty = l * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    def InverseEquisolidPointMap_vector(self, x, y, r):
        theta_max = np.pi / 2
        d = np.sqrt(x ** 2 + y ** 2)
        alpha = np.arctan2(y, x)
        f = r / (2 * np.sin(theta_max / 2))
        theta = np.arctan2(d, f)
        l = f * (2 * np.sin(theta / 2))
        tx = l * np.cos(alpha)
        ty = l * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    def InverseStereoGraphicPointMap_vector(self, x, y, r):
        theta_max = np.pi / 2
        d = np.sqrt(x ** 2 + y ** 2)
        alpha = np.arctan2(y, x)
        f = r / (2 * np.tan(theta_max / 2))
        theta = np.arctan2(d, f)
        l = f * 2 * np.tan(theta / 2)
        tx = l * np.cos(alpha)
        ty = l * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    def InverseOrthoGraphicPointMap_vector(self, x, y, r):
        theta_max = np.pi / 2
        d = np.sqrt(x ** 2 + y ** 2)
        alpha = np.arctan2(y, x)
        f = r / np.sin(theta_max)
        theta = np.arctan2(d, f)
        l = f * np.sin(theta)
        tx = l * np.cos(alpha)
        ty = l * np.sin(alpha)
        new_x = np.where(x > 0, np.abs(tx), -np.abs(tx))
        new_y = np.where(y > 0, np.abs(ty), -np.abs(ty))
        return new_x, new_y

    """
    用于 Label 转换的坐标变换(EquidistantPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标(原图坐标系原点位于图像左上角)
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def EquidistantLabelPoint(self,undistort_image,x, y, r):
        y1 = y -undistort_image.shape[0]/2
        x1 =  undistort_image.shape[1]/2 -x
        # 计算对应的原图像坐标
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x1 * x1 + y1 * y1)

        if x1 == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y1, x1)

        f = r / theta_max
        l = f * math.atan2(d, f)
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)
        new_x = (undistort_image.shape[1]/2 - new_x)
        new_y = (undistort_image.shape[0]/2 + new_y)    
        # distorted_keypoints.append([int(y), int(x)])
        
        # distorted_keypoints = np.array(distorted_keypoints)
        return new_y,new_x


    """
    用于 Label 转换的坐标变换(EquisolidPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标(原图坐标系原点位于图像左上角)
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def EquisolidLabelPoint(self,undistort_image,x, y, r):
        y1 = y -undistort_image.shape[0]/2
        x1 =  undistort_image.shape[1]/2 -x
        # 计算对应的原图像坐标
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x1 * x1 + y1 * y1)

        if x1 == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y1, x1)

        f = r / (2*math.sin(theta_max/2))
        theta = math.atan2(d, f)
        l = f * (2*math.sin(theta/2))
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)
        new_x = (undistort_image.shape[1]/2 - new_x)
        new_y = (undistort_image.shape[0]/2 + new_y)    
        # distorted_keypoints.append([int(y), int(x)])
        
        # distorted_keypoints = np.array(distorted_keypoints)
        return new_y,new_x


    """
    用于 Label 转换的坐标变换(StereoGraphicPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标(原图坐标系原点位于图像左上角)
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def StereoGraphicLabelPoint(self,undistort_image,x, y, r):
        y1 = y -undistort_image.shape[0]/2
        x1 =  undistort_image.shape[1]/2 -x
        # 计算对应的原图像坐标
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x1 * x1 + y1 * y1)

        if x1 == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y1, x1)

        f = r / (2*math.tan(theta_max/2))
        theta = math.atan2(d, f)
        l = f * 2*math.tan(theta/2)
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)
        new_x = (undistort_image.shape[1]/2 - new_x)
        new_y = (undistort_image.shape[0]/2 + new_y)  
        # distorted_keypoints.append([int(y), int(x)])
        
        # distorted_keypoints = np.array(distorted_keypoints)
        return new_y,new_x


    """
    用于 Label 转换的坐标变换(OrthoGraphicPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标(原图坐标系原点位于图像左上角)
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def OrthoGraphicLabelPoint(self,undistort_image,x, y, r):
        y1 = y -undistort_image.shape[0]/2
        x1 =  undistort_image.shape[1]/2 -x
        # 计算对应的原图像坐标
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x1 * x1 + y1 * y1)

        if x1 == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y1, x1)

        f = r / math.sin(theta_max)
        theta = math.atan2(d, f)
        l = f * math.sin(theta)
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)
        new_x = (undistort_image.shape[1]/2 - new_x)
        new_y = (undistort_image.shape[0]/2 + new_y)    
        # distorted_keypoints.append([int(y), int(x)])
        
        # distorted_keypoints = np.array(distorted_keypoints)
        return new_y,new_x 

    """
    用于 Label 转换的坐标变换(KBPointMap 函数的反函数）
    参数：
        x,y : 输入参数，需转换的原图坐标(原图坐标系原点位于图像左上角)
        new_x,new_y : 输出值，转换后的鱼眼图片中相应的坐标
        r : 输入参数，鱼眼半径
    """
    def KBLabelPoint(self,undistort_image,x, y, r):
        k1 = -0.20278933896605422
        k2 = 0.08288339931995303
        k3 = -0.06689834182401695
        k4 = 0.023465066104937603
        coefficients = [k1, k2, k3, k4]


        y1 = y -undistort_image.shape[0]/2
        x1 =  undistort_image.shape[1]/2 -x
        # 计算对应的原图像坐标
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        d = math.sqrt(x1 * x1 + y1 * y1)
        # 计算 theta_d，根据给定的 KB 多项式系数
        theta_d = theta_max * (1 + np.dot(np.power(theta_max, 2 * np.arange(1, self.degree + 1)), coefficients))
        if x1 == 0:
            alpha = math.pi / 2
        else:
            alpha = math.atan2(y1, x1)

        f = r / theta_d
        theta = math.atan2(d, f)
        l = f * theta
        new_x = l * math.cos(alpha)
        new_y = l * math.sin(alpha)
        new_x = (undistort_image.shape[1]/2 - new_x)
        new_y = (undistort_image.shape[0]/2 + new_y)    
        # distorted_keypoints.append([int(y), int(x)])
        
        # distorted_keypoints = np.array(distorted_keypoints)
        return new_y,new_x 



        return bbx1, bbx2, bby1, bby2

    def remove_curved_black_edges(self,image):
        # 转换为灰度图像
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 边缘检测
        edges = cv2.Canny(gray, 50, 150)
        
        # 寻找图像轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 找到最大轮廓
        max_contour = max(contours, key=cv2.contourArea)
        
        # 拟合曲线
        (x, y), (w, h), angle = cv2.fitEllipse(max_contour)
        
        # 旋转图像
        rows, cols = image.shape[:2]
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        rotated_image = cv2.warpAffine(image, M, (cols, rows))
        
        # 裁剪图像
        cropped_image = rotated_image[int(y-h/2):int(y+h/2), int(x-w/2):int(x+w/2)]
        
        return cropped_image
    """
    批量处理 Label 转换：将原图 Label 中的 2D 框的左上和右下顶点坐标转换为鱼眼图片中相应的坐标
    参数：
        coefficients: [B, 4] (畸变系数，批量)
        undistort_image: [H, W, 3] (图像的形状)
        x: [B, N] (批量的 x 坐标)
        y: [B, N] (批量的 y 坐标)
        r: 标量 (半径)
        undistort_image: [B, H, W, 3] (批量的图像)
    返回值：
        new_y, new_x: [B, N] (批量的变换后的 y 和 x 坐标)
    """
    def KBLabelPointBatch(self,coefficients, undistort_image, x, y, r):
        # coefficients: [B, 4]  (4表示多项式的四个系数k1, k2, k3, k4)
        # x, y: [B, N]  (每个批次中的N个点的x, y坐标)
        B, N = x.shape  # 获取批次大小和每批次的点数

        undistort_image = undistort_image[-2:]

        # 计算每个点的相对位置
        y1 = y - undistort_image.shape[0] / 2
        x1 = undistort_image.shape[1] / 2 - x
        d = torch.sqrt(x1**2 + y1**2)  # 计算每个点的距离

        theta_max = math.pi / 2  # 鱼眼镜头半视场角

        # 批量计算 theta_d，使用 coefficients 和 theta_max
        theta_d = theta_max * (1 + torch.sum(coefficients.unsqueeze(1) * torch.pow(theta_max, 2 * torch.arange(1, 5).to(coefficients.device)), dim=2))

        # 批量计算 alpha 和其他变换
        alpha = torch.atan2(y1, x1)
        f = r / theta_d
        theta = torch.atan2(d, f)
        l = f * theta

        # 计算新的 x, y 坐标
        new_x = l * torch.cos(alpha)
        new_y = l * torch.sin(alpha)

        # 将新的坐标转换回图像坐标系
        new_x = (undistort_image.shape[1] / 2 - new_x)
        new_y = (undistort_image.shape[0] / 2 + new_y)

        return new_y, new_x  # 返回批次内的变换后的坐标
    def KBLabelPointBatch_numpy(self,coefficients, x, y, r):
        """
        coefficients: [B, 4] (畸变系数，批量)
        undistort_image: [H, W, 3] (图像的形状)
        x, y: [B, N] (批量的 x 和 y 坐标)
        r: 标量 (半径)
        """

        # 计算中心坐标偏移
        # y1 = y - undistort_image.shape[0] / 2
        # x1 = undistort_image.shape[1] / 2 - x

        # 计算距离 d
        d = np.sqrt(x ** 2 + y ** 2)

        # 计算 theta_d，使用 KB 畸变系数
        theta_max = math.pi / 2  # 鱼眼镜头半视场角
        theta_d = theta_max * (1 + np.dot(np.power(theta_max, 2 * np.arange(1,5)), coefficients))

        # 计算角度 alpha
        alpha = np.arctan2(y, x)

        # 计算焦距 f 和角度 theta
        f = r / theta_d
        theta = np.arctan2(d, f)

        # 计算长度 l
        l = f * theta

        # 计算新坐标
        new_x = l * np.cos(alpha)
        new_y = l * np.sin(alpha)

        # 处理图像中线处的错位
        new_x = np.where(x > 0, abs(new_x), -abs(new_x))
        new_y = np.where(y > 0, abs(new_y), -abs(new_y))
        # 将新坐标平移回图像坐标系
        # new_x = (undistort_image.shape[1] / 2 - new_x)
        # new_y = (undistort_image.shape[0] / 2 + new_y)

        return new_x, new_y  # 返回批次内的变换后的坐标
if __name__ == "__main__":
    import time
    dataTrans = DataTransformation()
    # undistort_image = cv2.imread("/mnt/nvme0/Clement_Workspace/ADE_train_00001472.jpg")
    # undistort_image = cv2.imread("E:/fisheye_dataset/original/000000302089.jpg",cv2.IMREAD_GRAYSCALE)
    # undistort_image = cv2.imread("F:/fisheye_dataset/256_scale/000000302089.jpg")
    undistort_image = cv2.imread("DSC_0286.JPG")
    cv2.imwrite("undistort_image.jpg", undistort_image)
    # 测试原始的方法
    print("测试原始方法：")
    start_time = time.time()
    mapx, mapy = dataTrans.RectifyMap(dataTrans.EquidistantPointMap,undistort_image.shape[1]/2,int(undistort_image.shape[1]),undistort_image.shape[0],undistort_image.shape[1])
    print(f"RectifyMap time: {time.time() - start_time:.2f} seconds")
    distort_image = dataTrans.UndisImage(undistort_image, mapx, mapy)
    print(f"UndisImage time: {time.time() - start_time:.2f} seconds")
    cv2.imwrite("distort_image1.jpg", distort_image)

    # 测试使用vector化的函数
    print("测试使用vector化的函数：")
    start_time = time.time()
    mapx, mapy = dataTrans.RectifyMap_vector(dataTrans.OrthoGraphicProjection_vector,undistort_image.shape[1]/2,int(undistort_image.shape[1]),undistort_image.shape[0],undistort_image.shape[1])
    print(f"RectifyMap time: {time.time() - start_time:.2f} seconds")
    distort_image = dataTrans.UndisImage(undistort_image, mapx, mapy)
    print(f"UndisImage time: {time.time() - start_time:.2f} seconds")
    cv2.imwrite("distort_image2.jpg", distort_image)
    # 测试使用cv的函数
    print("测试使用cv的函数：")
    start_time = time.time()
    mapx, mapy = dataTrans.RectifyMap_vector_cv(dataTrans.EquisolidProjection_vector,undistort_image.shape[1]/2,int(undistort_image.shape[1]),undistort_image.shape[0],undistort_image.shape[1])
    print(f"RectifyMap time: {time.time() - start_time:.2f} seconds")
    distort_image = cv2.remap(undistort_image, mapx, mapy, cv2.INTER_NEAREST)
    print(f"UndisImage time: {time.time() - start_time:.2f} seconds")
    mapx, mapy = dataTrans.RectifyMap2_vector_cv(dataTrans.InverseEquisolidPointMap_vector,undistort_image.shape[1]/2,int(undistort_image.shape[1]),undistort_image.shape[0],undistort_image.shape[1])
    remap_2 = cv2.remap(distort_image, mapx, mapy, cv2.INTER_NEAREST)
    print(f"inverseUndisImage time: {time.time() - start_time:.2f} seconds")
    cv2.imwrite("distort_image3.jpg", distort_image)
    cv2.imwrite("inverse_distort_image.jpg", remap_2)




