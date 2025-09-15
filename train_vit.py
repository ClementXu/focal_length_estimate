import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F

# 配置
cfg = {
    "use_kitti": False,
    "use_nyu": True,
    "use_sunrgbd": False,
    "use_blendedmvs": True,
    "use_kitti_raw": True,
    "kitti_raw_path": "/mnt/datasets/KITTI",
    "nyu_path": "nyudepthv2",
    "sunrgbd_path": "/path/to/sunrgbd",
    "sunrgbd_intrinsics": "/path/to/intrinsics.json",
    "blendedmvs_path": "blendedMVS",
    "sample_ratio": 0.2,
    "val_ratio": 0.1,
    "target_size": (384, 1280)
}

# 初始化数据集
train_dataset = FocalDataset(cfg, split='train')
val_dataset = FocalDataset(cfg, split='val')

# 创建DataLoader
train_loader = DataLoader(
    train_dataset, 
    batch_size=32,  # 增大批大小提高训练效率
    shuffle=True,
    num_workers=8
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4
)

# 初始化模型
model = FocalLengthEstimator(
    img_size=cfg["target_size"],
    hidden_expand=768
)

# 训练设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 优化器和学习率调度器
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5, verbose=True)

# 训练循环
best_val_loss = float('inf')
for epoch in range(100):
    model.train()
    epoch_loss = 0
    
    for batch in train_loader:
        images = batch["image"].to(device)
        focals = batch["focal"].to(device)
        
        # 前向传播
        focal_pred = model(images)
        
        # 计算损失
        loss = F.l1_loss(focal_pred, focals)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    # 计算平均训练损失
    epoch_loss /= len(train_loader)
    
    # 验证步骤
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            focals = batch["focal"].to(device)
            
            focal_pred = model(images)
            val_loss += F.l1_loss(focal_pred, focals).item()
    
    val_loss /= len(val_loader)
    
    # 更新学习率
    scheduler.step(val_loss)
    
    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
    
    print(f"Epoch {epoch+1}/{100} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}")

# 测试/推理代码
def predict_focal_length(image_path, model, target_size=(384, 1280)):
    """预测单张图像的焦距"""
    # 加载并预处理图像
    img = Image.open(image_path).convert('RGB')
    preprocess = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])
    img_tensor = preprocess(img).unsqueeze(0)
    
    # 预测
    model.eval()
    with torch.no_grad():
        focal_pred = model(img_tensor.to(device))
    
    # 解析结果
    focal_pred = focal_pred.cpu().numpy()[0]
    
    print(f"Predicted focal lengths: fx={focal_pred[0]:.2f}, fy={focal_pred[1]:.2f}")
    return focal_pred