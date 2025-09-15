import torch.nn as nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights

class FocalEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.reg_head = nn.Sequential(
            nn.Linear(1000, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 4)
        )

    def forward(self, x):
        feats = self.backbone(x)
        pred_focal = self.reg_head(feats)
        return pred_focal