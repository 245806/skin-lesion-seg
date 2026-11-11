import os
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class ISICDataset(Dataset):
    def __init__(self, csv_file, img_dir, mask_dir, transform=None):
        """
        初始化 Dataset
        :param csv_file: 包含 'image_name' 和 'mask_name' 的 CSV 文件
        :param img_dir: 原图文件夹路径
        :param mask_dir: 掩膜文件夹路径
        :param transform: Albumentations 数据增强管线
        """
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 获取文件名
        img_name = self.data.iloc[idx]['image_name']
        mask_name = self.data.iloc[idx]['mask_name']
        
        # 拼接完整路径
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # 读取图像 (OpenCV 读进来默认是 BGR)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # 转为 RGB
        
        # 读取掩膜 (灰度图即可)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # 将掩膜非零像素统一为 1 (开题报告要求)
        mask = (mask > 127).astype('float32')

        # 数据增强与预处理
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # 掩膜增加通道维度，变成 [1, 256, 256]，与模型输出的单通道一致
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)

        return image, mask

# ================= 定义数据增强管线 =================
def get_transforms(image_size=256):
    # 训练集增强 (你开题报告里写的参数)
    train_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
       A.RandomResizedCrop(size=(image_size, image_size), scale=(0.9, 1.0), p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        # 归一化 (ImageNet 均值和方差)
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    # 验证集和测试集只做 Resize 和 Normalize
    val_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    return train_transform, val_transform