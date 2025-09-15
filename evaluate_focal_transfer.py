import torch
import torch.nn.functional as F
from torchvision.utils import save_image


def project_to_world(xyz_cam, pose):
    return torch.einsum('ij,hwj->hwi', pose[:3, :3], xyz_cam) + pose[:3, 3]

def project_to_camera(world_points, pose):
    return torch.einsum('ij,hwj->hwi', torch.inverse(pose[:3, :3]), world_points - pose[:3, 3])

def apply_projection(points_3d, K):
    x = points_3d[..., 0] / points_3d[..., 2]
    y = points_3d[..., 1] / points_3d[..., 2]
    u = x * K[0, 0] + K[0, 2]
    v = y * K[1, 1] + K[1, 2]
    return torch.stack([u, v], dim=-1)

def fisheye_projection(points_3d, K):
    x, y, z = points_3d[..., 0], points_3d[..., 1], points_3d[..., 2]
    norm = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = torch.acos(z / (norm + 1e-6))
    r = K[0, 0] * theta  # 等距投影模型: fx * theta
    phi = torch.atan2(y, x)
    u = K[0, 2] + r * torch.cos(phi)
    v = K[1, 2] + r * torch.sin(phi)
    return torch.stack([u, v], dim=-1)

def evaluate_projection_similarity(pinhole_img, predicted_K, depth_map, gt_pinhole_img, gt_K, pose):
    H, W = depth_map.shape
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    x = x.to(depth_map.device)
    y = y.to(depth_map.device)
    xyz_cam = torch.stack([(x - predicted_K[0, 2]) / predicted_K[0, 0],
                           (y - predicted_K[1, 2]) / predicted_K[1, 1],
                           torch.ones_like(x)], dim=-1) * depth_map.unsqueeze(-1)

    world_pts = project_to_world(xyz_cam, pose)
    cam_pts = project_to_camera(world_pts, pose)
    uv = apply_projection(cam_pts, gt_K)

    grid = torch.stack([2 * uv[..., 0] / W - 1, 2 * uv[..., 1] / H - 1], dim=-1)
    warped = F.grid_sample(pinhole_img.unsqueeze(0), grid.unsqueeze(0), align_corners=False)

    loss = F.mse_loss(warped, gt_pinhole_img.unsqueeze(0))
    return loss, warped.squeeze(0), cam_pts

def render_fisheye(cam_pts, K, source_img, W, H):
    uv = fisheye_projection(cam_pts, K)
    grid = torch.stack([2 * uv[..., 0] / W - 1, 2 * uv[..., 1] / H - 1], dim=-1)
    warped_fisheye = F.grid_sample(source_img.unsqueeze(0), grid.unsqueeze(0), align_corners=False)
    return warped_fisheye.squeeze(0)
