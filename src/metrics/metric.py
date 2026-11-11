import torch

def calculate_dice_iou(logits, targets, threshold=0.5):
    """
    计算 Dice 和 IoU
    :param logits: 模型输出的原始 logits
    :param targets: 真实的 mask (0 或 1)
    :param threshold: 阈值，默认 0.5
    """
    # 将模型输出经过 Sigmoid，并按照阈值二值化
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    
    smooth = 1e-5
    
    # 计算交集与并集
    intersection = (preds * targets).sum(dim=(1, 2, 3)) # 按 batch 维度求每个图的交点
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    
    # 计算 Dice 和 IoU
    dice = (2. * intersection + smooth) / (union + smooth)
    iou = (intersection + smooth) / (union - intersection + smooth)
    
    # 返回平均值
    return dice.mean().item(), iou.mean().item()