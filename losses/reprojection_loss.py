import torch.nn as nn
def reprojection_loss(pred_focal, gt_focal):
    return nn.functional.l1_loss(pred_focal, gt_focal)