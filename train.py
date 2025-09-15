import torch
from torch.utils.data import ConcatDataset, DataLoader
from datasets.kitti_dataset import KITTIDataset
from datasets.nyu_dataset import NYUDepthV2Dataset
from datasets.sunrgbd_dataset import SUNRGBDDataset
from datasets.blendedmvs_dataset import BlendedMVSDataset
from model.focal_estimator import FocalEstimator
from losses.reprojection_loss import reprojection_loss
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
# import wandb

cfg = {
    "use_kitti": False,
    "use_nyu": True,
    "use_sunrgbd": False,
    "use_blendedmvs": True,
    "use_kitti_raw": True,
    "use_megadepth": True,
    "use_eth3d": True,
    "split_seed": 42,
    "eth3d_path": "ETH3D_undistorted/ETH3D_undistorted",
    "megadepth_path": "megadepth1500",
    "kitti_raw_path": "/mnt/datasets/KITTI",
    "kitti_path": "/path/to/kitti",
    "nyu_path": "nyudepthv2",
    "sunrgbd_path": "/path/to/sunrgbd",
    "sunrgbd_intrinsics": "/path/to/intrinsics.json",
    "blendedmvs_path": "blendedMVS",
    "sample_ratio": 0.2,
    "val_ratio": 0.1,
}

def build_mixed_dataset(cfg, split='train'):
    datasets = []
    split_args = {
        "split": split,
        "val_ratio": cfg.get("val_ratio", 0.1),
        "seed": cfg.get("split_seed", 42)
    }
    if cfg.get("use_kitti"):
        from datasets.kitti_dataset import KITTIDataset
        datasets.append(KITTIDataset(cfg["kitti_path"], **split_args))
    if cfg.get("use_kitti_raw"):
        from datasets.kitti_dataset import KITTIDatasetRaw
        datasets.append(KITTIDatasetRaw(cfg["kitti_raw_path"], **split_args))
    if cfg.get("use_nyu"):
        from datasets.nyu_dataset import NYUDepthV2Dataset
        datasets.append(NYUDepthV2Dataset(cfg["nyu_path"], split=split))
    if cfg.get("use_sunrgbd"):
        from datasets.sunrgbd_dataset import SUNRGBDDataset
        datasets.append(SUNRGBDDataset(cfg["sunrgbd_path"], cfg["sunrgbd_intrinsics"], **split_args))
    if cfg.get("use_blendedmvs"):
        from datasets.blendedmvs_dataset import BlendedMVSDataset
        datasets.append(BlendedMVSDataset(cfg["blendedmvs_path"], **split_args))
    if cfg.get("use_megadepth"):
        from datasets.megadepth1500 import MegaDepth1500
        datasets.append(MegaDepth1500(cfg["megadepth_path"], "views.txt", **split_args))
    if cfg.get("use_eth3d"):
        from datasets.ETH3D import ETH3DUndistortedDataset
        datasets.append(ETH3DUndistortedDataset(cfg["eth3d_path"], **split_args))
    return ConcatDataset(datasets)

# 创建训练集和验证集
train_dataset = build_mixed_dataset(cfg, split='train')
val_dataset = build_mixed_dataset(cfg, split='val')

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=160, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = FocalEstimator().cuda()
# 加载模型权重
# checkpoint_path = ''
# checkpoint = torch.load(checkpoint_path)
# model.load_state_dict(checkpoint['model_state_dict'])  # 注意 key，可能是 model 或其他
# print(f"Loaded model from {checkpoint_path}")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# if 'optimizer_state_dict' in checkpoint:
#     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

save_dir = "checkpoints"
os.makedirs(save_dir, exist_ok=True)

# 初始化可视化记录
train_loss_history = []
val_loss_history = []
best_val_loss = float('inf')

plt.figure(figsize=(10, 5))

for epoch in range(20):
    # 训练阶段
    model.train()
    epoch_train_loss = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/20 [Train]", ncols=100)
    
    for batch_idx, batch in enumerate(progress_bar):
        # 获取数据和目标值
        imgs = batch["img"].cuda()
        gt_focal = batch["focal"].cuda()       # [fx, fy] 形状 [batch_size, 2]
        gt_cx_cy = batch["cx_cy"].cuda()       # [cx, cy] 形状 [batch_size, 2]
        
        # 组合为目标张量 [fx, fy, cx, cy]
        gt_full = torch.cat([gt_focal, gt_cx_cy], dim=1)  # 形状 [batch_size, 4]
        
        # # 前向传播
        # optimizer.zero_grad()
        # predictions = model(imgs)  # 预测值 [batch_size, 4]
        
        # # 计算损失
        # focal_loss = F.mse_loss(predictions[:, :2], gt_focal)
        # cxcy_loss = F.mse_loss(predictions[:, 2:], gt_cx_cy)
        # loss = focal_loss + cxcy_loss  # 可以调整权重
        
        # 确保focal值是一维的
        if len(gt_full.shape) > 1:
            gt_full = gt_full.view(-1)
        
        pred_focal = model(imgs)
        
        # 确保预测值是一维的
        if len(pred_focal.shape) > 1:
            pred_focal = pred_focal.view(-1)
        
        loss = reprojection_loss(pred_focal, gt_full)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_train_loss += loss.item() * imgs.size(0)
        progress_bar.set_postfix(loss=loss.item())
    
    avg_train_loss = epoch_train_loss / len(train_loader.dataset)
    train_loss_history.append(avg_train_loss)
    
    # 验证阶段
    model.eval()
    epoch_val_loss = 0
    val_predictions = []
    val_targets = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/20 [Val]", ncols=100):
            imgs, gt_focal = batch["img"].cuda(), batch["focal"].cuda()
            gt_focal = batch["focal"].cuda()       # [fx, fy] 形状 [batch_size, 2]
            gt_cx_cy = batch["cx_cy"].cuda()       # [cx, cy] 形状 [batch_size, 2]
        
            # 组合为目标张量 [fx, fy, cx, cy]
            gt_full = torch.cat([gt_focal, gt_cx_cy], dim=1)
            
            # 确保focal值是一维的
            if len(gt_full.shape) > 1:
                gt_full = gt_full.view(-1)
            
            pred_focal = model(imgs)
            
            # 确保预测值是一维的
            if len(pred_focal.shape) > 1:
                pred_focal = pred_focal.view(-1)
            
            loss = reprojection_loss(pred_focal, gt_full)
            
            epoch_val_loss += loss.item() * imgs.size(0)
            val_predictions.append(pred_focal.cpu().numpy())
            val_targets.append(gt_full.cpu().numpy())
    
    # 连接所有批次的预测值和目标值
    all_val_predictions = np.concatenate(val_predictions)
    all_val_targets = np.concatenate(val_targets)
    
    avg_val_loss = epoch_val_loss / len(val_loader.dataset)
    val_loss_history.append(avg_val_loss)
    
    # 更新最佳模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
    
    # 打印epoch统计信息
    print(f"\nEpoch {epoch+1}/20")
    print(f"Train Loss: {avg_train_loss:.4f}  Val Loss: {avg_val_loss:.4f}")
    
    # 可视化1: 损失曲线
    plt.clf()
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_history, label='Train Loss')
    plt.plot(val_loss_history, label='Val Loss')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 可视化2: 预测vs真实值（随机选择样本）
    plt.subplot(1, 2, 2)
    
    # 确保我们有足够的数据点
    n_samples = min(100, len(all_val_targets))
    indices = np.random.choice(len(all_val_targets), n_samples, replace=False)
    sample_pred = all_val_predictions[indices]
    sample_gt = all_val_targets[indices]
    
    # 确保是1D数组
    min_val = min(sample_gt.min(), sample_pred.min())
    max_val = max(sample_gt.max(), sample_pred.max())
    
    plt.scatter(sample_gt, sample_pred, c='blue', alpha=0.6)
    plt.plot([min_val, max_val], 
             [min_val, max_val], 
             'r--', label='Perfect Prediction')
    plt.title('Prediction vs Ground Truth')
    plt.xlabel('Ground Truth Focal Length')
    plt.ylabel('Predicted Focal Length')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # 保存实时更新图
    plt.savefig(os.path.join(save_dir, f"training_progress_epoch{epoch}.png"))
    
    # 保存检查点
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
    }, os.path.join(save_dir, f"focal_estimator_epoch{epoch}.pth"))

# 最终可视化报告
print("\nTraining Completed!")
print(f"Best Validation Loss: {best_val_loss:.4f}")
plt.close()

# 生成最终分析图
plt.figure(figsize=(15, 5))

# 1. 完整训练曲线
plt.subplot(1, 3, 1)
plt.plot(train_loss_history, 'o-', label='Train Loss')
plt.plot(val_loss_history, 's-', label='Val Loss')
plt.title('Training History')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# 2. 预测值分布
plt.subplot(1, 3, 2)
errors = all_val_predictions - all_val_targets
plt.hist(errors, bins=50, alpha=0.7)
plt.title('Prediction Error Distribution')
plt.xlabel('Error (Prediction - Truth)')
plt.grid(True)

# 3. 相关性分析
plt.subplot(1, 3, 3)
plt.scatter(all_val_targets, all_val_predictions, alpha=0.3)
plt.plot([all_val_targets.min(), all_val_targets.max()], 
         [all_val_targets.min(), all_val_targets.max()], 
         'r-', linewidth=2)
plt.title('Final Prediction Correlation')
plt.xlabel('Ground Truth')
plt.ylabel('Predictions')
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "final_analysis.png"))