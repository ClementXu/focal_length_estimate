import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class PurePyTorchViT_FocalEstimator(nn.Module):
    """
    不使用Transformers库的ViT骨干网络 + 焦距回归头
    """
    def __init__(self, img_size=(384, 1280), hidden_expand=512, depth_head=True):
        super().__init__()
        self.img_size = img_size
        self.depth_head = depth_head
        
        # 使用PyTorch内置的ViT模型
        self.backbone = models.vit_b_16(pretrained=True)
        
        # 获取ViT配置参数
        patch_size = self.backbone.conv_proj.kernel_size[0]
        num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        # 计算上采样比例
        h_ratio = img_size[0] // (img_size[0] // patch_size)
        w_ratio = img_size[1] // (img_size[1] // patch_size)
        self.scale_factors = (h_ratio, w_ratio)
        
        # 修改位置编码以匹配输入尺寸
        self._adjust_positional_encoding()
        
        # 焦距回归头 (输出fx, fy两个值)
        hidden_size = 768  # ViT-b-16的隐藏层大小
        self.focal_regressor = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_expand),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_expand, hidden_expand // 2),
            nn.GELU(),
            nn.Linear(hidden_expand // 2, 2)  # 输出fx, fy
        )
        
        # 深度估计头（可选）
        if depth_head:
            # 特征重塑
            self.feature_reshape = nn.Conv2d(hidden_size, hidden_size // 2, kernel_size=1)
            
            # 上采样路径
            self.depth_decoder = nn.Sequential(
                nn.Conv2d(hidden_size // 2, 256, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=self.scale_factors, mode='bilinear', align_corners=False),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                
                nn.Conv2d(256, 128, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=(2, 2), mode='bilinear', align_corners=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                
                nn.Conv2d(128, 64, kernel_size=3, padding=1),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.Conv2d(32, 1, kernel_size=1)  # 输出单通道深度图
            )
        else:
            self.depth_decoder = None
            
        # 移除原始分类头
        self.backbone.heads = nn.Identity()
        
        # 权重初始化
        self._init_weights()
        
    def _adjust_positional_encoding(self):
        """调整位置编码以匹配新的输入尺寸"""
        # 原始位置编码尺寸
        orig_pos_embed = self.backbone.encoder.pos_embedding
        
        # 新网格尺寸
        new_grid_size = (self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size)
        
        # 插值位置编码
        self.backbone.encoder.pos_embedding = nn.Parameter(
            F.interpolate(
                orig_pos_embed.unsqueeze(0).permute(0, 3, 1, 2), 
                size=new_grid_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0).permute(1, 2, 0)
        )
    
    def _init_weights(self):
        # 回归头初始化
        for m in self.focal_regressor:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
                
        # 深度头上采样路径初始化
        if self.depth_head:
            for m in self.depth_decoder:
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 提取ViT特征
        tokens = self.backbone._process_input(x)  # [batch, seq_len, hidden_size]
        
        # 添加位置编码
        tokens = tokens + self.backbone.encoder.pos_embedding
        
        # 通过Transformer编码器
        for block in self.backbone.encoder.layers:
            tokens = block(tokens)
        
        # 提取[CLS] token用于回归焦距
        cls_token = tokens[:, 0, :]  # [batch, hidden_size]
        focal_pred = self.focal_regressor(cls_token)
        
        # 处理深度估计（如果需要）
        depth_pred = None
        if self.depth_head:
            # 提取patch tokens
            patch_tokens = tokens[:, 1:, :]  # [batch, num_patches, hidden_size]
            
            # 重塑为特征图
            batch_size, _, hidden_dim = patch_tokens.shape
            h = self.img_size[0] // self.patch_size
            w = self.img_size[1] // self.patch_size
            feature_map = patch_tokens.permute(0, 2, 1).view(batch_size, hidden_dim, h, w)
            
            # 通过深度估计头
            reshaped = self.feature_reshape(feature_map)
            depth_pred = self.depth_decoder(reshaped)
        
        # 应用激活函数限制焦距范围
        focal_pred = 500 + 1000 * torch.sigmoid(focal_pred)
        
        return focal_pred, depth_pred