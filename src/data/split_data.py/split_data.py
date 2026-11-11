import os
import shutil
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

# ================= 配置路径 =================
# 获取当前脚本所在目录的绝对路径，方便跨平台运行
BASE_DIR = r'D:\graduation\skin-lesion-git add .seg'
RAW_IMG_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'images')
RAW_MASK_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'masks')
SPLIT_DIR = os.path.join(BASE_DIR, 'data', 'splits')
os.makedirs(SPLIT_DIR, exist_ok=True)

def get_area_ratio(mask_path):
    """计算掩膜中病灶区域占全图的比例，用于分层划分"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return 0.0
    # 假设掩膜中非零像素为病灶
    return np.count_nonzero(mask) / (mask.shape[0] * mask.shape[1])

def main():
    # 1. 扫描所有图像并配对
    img_files = sorted([f for f in os.listdir(RAW_IMG_DIR) if f.endswith('.jpg')])
    data_pairs = []
    
    print("正在扫描并校验数据...")
    for img_name in img_files:
        base_name = img_name.replace('.jpg', '')
        mask_name = base_name + '_segmentation.png'
        mask_path = os.path.join(RAW_MASK_DIR, mask_name)
        
        # 清洗规则：剔除找不到掩膜的图，或者全黑掩膜
        if not os.path.exists(mask_path):
            continue
            
        area_ratio = get_area_ratio(mask_path)
        if area_ratio < 0.001:  # 面积太小（可能是坏图）
            continue
            
        data_pairs.append({
            'image_name': img_name,
            'mask_name': mask_name,
            'area_ratio': area_ratio
        })
        
    df = pd.DataFrame(data_pairs)
    print(f"成功配对且通过清洗的样本数: {len(df)} 张")

    if len(df) == 0:
        print("警告：没有找到数据，请检查 data/raw/images 和 masks 目录！")
        return

    # 2. 按照病灶面积大小分箱（分层依据）
    # 分为 5 个层级，让模型能学到不同大小的病灶
    df['area_bin'] = pd.qcut(df['area_ratio'], q=5, labels=False, duplicates='drop')
    
    # 3. 划分数据集：70% 训练，10% 验证，20% 测试
    # 先分出 20% 作为测试集
    train_val_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df['area_bin']
    )
    
    # 再从剩下的 80% 中分出 10% 作为验证集 (10/80 = 0.125)
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.125, random_state=42, stratify=train_val_df['area_bin']
    )
    
    # 4. 保存为 CSV
    train_df.drop(columns=['area_bin'], inplace=True)
    val_df.drop(columns=['area_bin'], inplace=True)
    test_df.drop(columns=['area_bin'], inplace=True)
    
    train_df.to_csv(os.path.join(SPLIT_DIR, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(SPLIT_DIR, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(SPLIT_DIR, 'test.csv'), index=False)
    
    print("-" * 30)
    print(f"划分完成！")
    print(f"训练集: {len(train_df)} 张 (70%)")
    print(f"验证集: {len(val_df)} 张 (10%)")
    print(f"测试集: {len(test_df)} 张 (20%)")
    print(f"划分文件已保存在: {SPLIT_DIR}")

if __name__ == '__main__':
    main()