import torch
import torch.nn as nn

class BCEDiceLoss(nn.Module):
    """BCE 与 Dice 等权组合损失函数"""
    def __init__(self, weight_bce=0.5, weight_dice=0.5):
        super(BCEDiceLoss, self).__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        # 使用 BCEWithLogitsLoss，它自带 Sigmoid 操作，数值更稳定
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        # 1. BCE Loss
        bce_loss = self.bce(logits, targets)
        
        # 2. Soft Dice Loss
        # 先做 Sigmoid 把 logits 压缩到 0~1
        probs = torch.sigmoid(logits)
        # 计算交集和并集 (加上平滑项 smooth 防止分母为 0)
        smooth = 1e-5
        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        dice_loss = 1 - (2. * intersection + smooth) / (union + smooth)
        
        # 返回加权和
        return self.weight_bce * bce_loss + self.weight_dice * dice_loss