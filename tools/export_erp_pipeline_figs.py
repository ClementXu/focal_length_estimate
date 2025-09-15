import os
import argparse
import math
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def save_rgb(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# 新增：保存 u/v 映射与在 ERP 上叠加采样点
def save_uv_maps(u_map, v_map, W_e, H_e, out_dir, prefix):
    u_norm = np.clip(u_map / max(W_e - 1, 1), 0, 1)
    v_norm = np.clip(v_map / max(H_e - 1, 1), 0, 1)
    save_gray(u_norm, os.path.join(out_dir, f'{prefix}_erp_u_map.png'), cmap='jet')
    save_gray(v_norm, os.path.join(out_dir, f'{prefix}_erp_v_map.png'), cmap='jet')

def overlay_samples_on_erp(erp_img, u_map, v_map, out_path, stride=32, mask=None, bgr=(0,0,255)):
    vis = erp_img.copy()
    H_e, W_e = vis.shape[:2]
    uu = np.mod(u_map, W_e - 1e-6)
    vv = np.clip(v_map, 0, H_e - 1e-6)
    for y in range(0, u_map.shape[0], stride):
        for x in range(0, u_map.shape[1], stride):
            if mask is not None and mask[y, x] == 0:
                continue
            u = int(round(uu[y, x])); v = int(round(vv[y, x]))
            cv2.circle(vis, (u, v), 2, bgr, -1, lineType=cv2.LINE_AA)
    save_rgb(vis, out_path)

def draw_target_grid(img, stride=32, color=(0,255,0)):
    vis = img.copy()
    H, W = vis.shape[:2]
    for x in range(0, W, stride):
        cv2.line(vis, (x, 0), (x, H-1), color, 1, lineType=cv2.LINE_AA)
    for y in range(0, H, stride):
        cv2.line(vis, (0, y), (W-1, y), color, 1, lineType=cv2.LINE_AA)
    return vis

# ========== 3D60 风格的 ERP 映射（像素中心） ==========
def erp_pix_to_lonlat(u, v, W, H):
    # u, v 为像素坐标（0..W-1, 0..H-1），使用像素中心 (u+0.5, v+0.5)
    lon = 2.0 * np.pi * ((u + 0.5) / W - 0.5)           # [-pi, pi]
    lat = np.pi * (0.5 - (v + 0.5) / H)                 # [-pi/2, pi/2]
    return lon, lat

def lonlat_to_erp_pix(lon, lat, W, H):
    # 逆映射，同样使用像素中心约定；输出为浮点坐标
    u = W * (lon / (2.0 * np.pi) + 0.5) - 0.5
    v = H * (0.5 - lat / np.pi) - 0.5
    return u.astype(np.float32), v.astype(np.float32)

# ========== 欧拉角到旋转矩阵（3D60 约定：Yaw-θ绕Y，Pitch-ψ绕X，Roll-γ绕Z）==========
def euler_to_R(theta_deg, psi_deg, gamma_deg):
    th = np.deg2rad(theta_deg)  # yaw (水平角，绕Y)
    ps = np.deg2rad(psi_deg)    # pitch (俯仰，绕X)
    gm = np.deg2rad(gamma_deg)  # roll (翻滚，绕Z)
    Ry = np.array([[ np.cos(th), 0, np.sin(th)],
                   [         0, 1,         0],
                   [-np.sin(th), 0, np.cos(th)]], dtype=np.float64)
    Rx = np.array([[1,         0,          0],
                   [0,  np.cos(ps), -np.sin(ps)],
                   [0,  np.sin(ps),  np.cos(ps)]], dtype=np.float64)
    Rz = np.array([[ np.cos(gm), -np.sin(gm), 0],
                   [ np.sin(gm),  np.cos(gm), 0],
                   [         0,           0, 1]], dtype=np.float64)
    # 注意顺序：先 yaw(Ry)，再 pitch(Rx)，最后 roll(Rz)
    return (Rz @ Rx @ Ry).astype(np.float64)

def save_gray(img, path, vmin=None, vmax=None, cmap='viridis'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(4,4)); plt.axis('off')
    plt.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close()

def save_rgb(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def load_first_erp(split_txt, delimiter=" "):
    with open(split_txt, 'r', encoding='utf-8') as f:
        line = f.readline().strip()
    leftRGB = line.split(delimiter)[0]
    img = Image.open(leftRGB).convert('RGB')
    return np.array(img), leftRGB

# ---------- Step1：针孔归一化与方向模长 ----------
def step1_pinhole_norm_maps(W, H, fx, fy, cx, cy):
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    x_n = (jj - cx) / fx
    y_n = (ii - cy) / fy
    denom = np.sqrt(x_n**2 + y_n**2 + 1.0)
    dir_mag = 1.0 / denom
    return x_n, y_n, dir_mag

# ---------- Step1：鱼眼等距模型 r-phi-theta ----------
def step1_fisheye_r_phi_maps(W, H, cx, cy, f_fish):
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    dx = jj - cx
    dy = ii - cy
    r = np.sqrt(dx*dx + dy*dy)
    phi = np.arctan2(dy, dx)
    theta = r / max(f_fish, 1e-6)  # 等距 r = f * theta
    return r, phi, theta

# ---------- Step2：针孔方向向量 -> 世界方向 -> 经纬度（3D60 风格）----------
def pinhole_step2_lonlat(W, H, fx, fy, cx, cy, R_wc):
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    x_n = (jj - cx) / fx
    y_n = (ii - cy) / fy
    dirs = np.stack([x_n, y_n, np.ones_like(x_n)], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    world_dirs = (R_wc @ dirs.reshape(-1,3).T).T
    world_dirs = world_dirs / np.linalg.norm(world_dirs, axis=1, keepdims=True)
    world_dirs = world_dirs.reshape(H, W, 3)
    # 经纬度（3D60）：lon = atan2(x, y), lat = asin(z)
    x,y,z = world_dirs[...,0], world_dirs[...,1], world_dirs[...,2]
    lon = np.arctan2(x, y)
    lat = np.arcsin(np.clip(z, -1.0, 1.0))
    return lon, lat

# ---------- Step2：鱼眼方向 -> 世界方向 -> 与单位球相交 -> 经纬度 ----------
def fisheye_step2_lonlat(W, H, cx, cy, f_fish, R_wc):
    r, phi, theta = step1_fisheye_r_phi_maps(W, H, cx, cy, f_fish)
    dirs = np.stack([np.sin(theta)*np.cos(phi),
                     np.sin(theta)*np.sin(phi),
                     np.cos(theta)], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    world_dirs = (R_wc @ dirs.reshape(-1,3).T).T
    world_dirs = world_dirs / np.linalg.norm(world_dirs, axis=1, keepdims=True)
    world_dirs = world_dirs.reshape(H, W, 3)
    x,y,z = world_dirs[...,0], world_dirs[...,1], world_dirs[...,2]
    lon = np.arctan2(x, y)
    lat = np.arcsin(np.clip(z, -1.0, 1.0))
    return lon, lat, r  # r 用于最后视场掩膜

# ---------- Step3：按 3D60 逆映射采样 ERP（像素中心 & 环绕边界） ----------
def sample_from_erp(erp_img, lon, lat):
    H_e, W_e = erp_img.shape[:2]
    u, v = lonlat_to_erp_pix(lon, lat, W_e, H_e)
    # 边界处理按环绕：左右 wrap，上下 clamp
    u = np.mod(u, W_e - 1e-6).astype(np.float32)
    v = np.clip(v, 0, H_e - 1e-6).astype(np.float32)
    out = cv2.remap(erp_img, u, v, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_WRAP)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, default='splits/3dv19/test.txt')
    ap.add_argument('--delimiter', type=str, default=' ')
    ap.add_argument('--out', type=str, default='docs/figs/erp_pipeline')
    ap.add_argument('--W', type=int, default=512)
    ap.add_argument('--H', type=int, default=512)
    ap.add_argument('--fx', type=float, default=200.0)
    ap.add_argument('--fy', type=float, default=200.0)
    ap.add_argument('--f_fish', type=float, default=180.0)
    ap.add_argument('--theta', type=float, default=0.0)  # yaw (水平角，绕Y)
    ap.add_argument('--psi', type=float, default=45.0)    # pitch (俯仰，绕X)
    ap.add_argument('--gamma', type=float, default=0.0)   # roll (翻滚，绕Z)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ERP 输入（来自 3D60 split）
    erp_img, erp_path = load_first_erp(args.split, args.delimiter)
    save_rgb(erp_img, os.path.join(args.out, 'erp_input.png'))
    H_e, W_e = erp_img.shape[:2]
    # 目标视图参数
    W, H = args.W, args.H
    cx, cy = W/2.0, H/2.0
    R_wc = euler_to_R(args.theta, args.psi, args.gamma)

    # 针孔：Step1 可视化
    x_n, y_n, dir_mag = step1_pinhole_norm_maps(W, H, args.fx, args.fy, cx, cy)
    save_gray(x_n, os.path.join(args.out, 'step1_pinhole_xn.png'), cmap='coolwarm')
    save_gray(y_n, os.path.join(args.out, 'step1_pinhole_yn.png'), cmap='coolwarm')
    save_gray(dir_mag, os.path.join(args.out, 'step1_pinhole_dirnorm.png'))

    # 针孔：Step2 经纬度（3D60 定义）
    lon_p, lat_p = pinhole_step2_lonlat(W, H, args.fx, args.fy, cx, cy, R_wc)
    save_gray(lon_p, os.path.join(args.out, 'step2_pinhole_lon.png'), vmin=-np.pi, vmax=np.pi, cmap='twilight')
    save_gray(lat_p, os.path.join(args.out, 'step2_pinhole_lat.png'), vmin=-np.pi/2, vmax=np.pi/2, cmap='twilight')

    # 针孔：Step3 从 ERP 采样（像素中心 + 环绕）
    pinhole_view = sample_from_erp(erp_img, lon_p, lat_p)
    save_rgb(pinhole_view, os.path.join(args.out, 'step3_pinhole_view.png'))

    # 鱼眼：Step1 可视化
    r_map, phi_map, theta_map = step1_fisheye_r_phi_maps(W, H, cx, cy, args.f_fish)
    save_gray(r_map, os.path.join(args.out, 'step1_fisheye_r.png'))
    save_gray(phi_map, os.path.join(args.out, 'step1_fisheye_phi.png'), vmin=-np.pi, vmax=np.pi, cmap='twilight')
    save_gray(theta_map, os.path.join(args.out, 'step1_fisheye_theta.png'), vmin=0, vmax=np.pi/2)

    # 鱼眼：Step2 经纬度（世界方向）
    lon_f, lat_f, r_map = fisheye_step2_lonlat(W, H, cx, cy, args.f_fish, R_wc)
    save_gray(lon_f, os.path.join(args.out, 'step2_fisheye_lon.png'), vmin=-np.pi, vmax=np.pi, cmap='twilight')
    save_gray(lat_f, os.path.join(args.out, 'step2_fisheye_lat.png'), vmin=-np.pi/2, vmax=np.pi/2, cmap='twilight')

    # 鱼眼：Step3 采样 + 视场掩膜（r <= f_fish）
    fisheye_view = sample_from_erp(erp_img, lon_f, lat_f)
    mask = (r_map <= args.f_fish).astype(np.uint8)
    fisheye_view_masked = fisheye_view.copy()
    fisheye_view_masked[mask == 0] = 0
    save_rgb(fisheye_view_masked, os.path.join(args.out, 'step3_fisheye_view.png'))
    # 针孔：Step3
    pinhole_view = sample_from_erp(erp_img, lon_p, lat_p)
    save_rgb(pinhole_view, os.path.join(args.out, 'step3_pinhole_view.png'))

    # 新增：针孔 UV ↔ ERP 关联可视化
    u_p, v_p = lonlat_to_erp_pix(lon_p, lat_p, W_e, H_e)
    save_uv_maps(u_p, v_p, W_e, H_e, args.out, prefix='pinhole')
    overlay_samples_on_erp(erp_img, u_p, v_p,
                           os.path.join(args.out, 'pinhole_on_erp_overlay.png'),
                           stride=32, mask=None, bgr=(0,0,255))
    save_rgb(draw_target_grid(pinhole_view, stride=32, color=(0,255,0)),
             os.path.join(args.out, 'step3_pinhole_view_grid.png'))

    # 鱼眼：Step3
    fisheye_view = sample_from_erp(erp_img, lon_f, lat_f)
    mask = (r_map <= args.f_fish).astype(np.uint8)
    fisheye_view_masked = fisheye_view.copy()
    fisheye_view_masked[mask == 0] = 0
    save_rgb(fisheye_view_masked, os.path.join(args.out, 'step3_fisheye_view.png'))

    # 新增：鱼眼 UV ↔ ERP 关联可视化（仅视场内）
    u_f, v_f = lonlat_to_erp_pix(lon_f, lat_f, W_e, H_e)
    save_uv_maps(u_f, v_f, W_e, H_e, args.out, prefix='fisheye')
    overlay_samples_on_erp(erp_img, u_f, v_f,
                           os.path.join(args.out, 'fisheye_on_erp_overlay.png'),
                           stride=16, mask=mask, bgr=(0,128,0))
    save_rgb(draw_target_grid(fisheye_view_masked, stride=32, color=(255,0,0)),
             os.path.join(args.out, 'step3_fisheye_view_grid.png'))
    print(f"[OK] Saved figures to: {os.path.abspath(args.out)}")
    print(f"ERP source: {erp_path}")

if __name__ == '__main__':
    main()