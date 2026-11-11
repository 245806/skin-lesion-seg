import torch
from torch.utils.data import DataLoader
from src.datasets.isic_dataset import ISICDataset, get_transforms
import os

# 配置路径
BASE_DIR = r'D:\graduation\skin-lesion-seg'
CSV_FILE = os.path.join(BASE_DIR, 'data', 'splits', 'train.csv')
IMG_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'images')
MASK_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'masks')

# 获取数据增强
train_transform, _ = get_transforms()

# 实例化 Dataset
dataset = ISICDataset(CSV_FILE, IMG_DIR, MASK_DIR, transform=train_transform)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

print(f"训练集总样本数: {len(dataset)}")

# 尝试读取一个 batch 的数据
for images, masks in dataloader:
    print(f"图像 batch 尺寸: {images.shape}")  # 应该是 [4, 3, 256, 256]
    print(f"掩膜 batch 尺寸: {masks.shape}")   # 应该是 [4, 1, 256, 256]
    print(f"图像数值范围: {images.min():.2f} ~ {images.max():.2f}")
    print(f"掩膜唯一值: {torch.unique(masks)}") # 应该是 0.0 和 1.0
    break # 只测一个 batch