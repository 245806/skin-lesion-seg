import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# 导入我们自己写的模块
from datasets.isic_dataset import ISICDataset, get_transforms
from models.unet import UNet
from losses.loss import BCEDiceLoss
from metrics.metric import calculate_dice_iou
# ================= 配置参数 =================
BASE_DIR = r'D:\graduation\skin-lesion-seg'
TRAIN_CSV = os.path.join(BASE_DIR, 'data', 'splits', 'train.csv')
VAL_CSV = os.path.join(BASE_DIR, 'data', 'splits', 'val.csv')
IMG_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'images')
MASK_DIR = os.path.join(BASE_DIR, 'data', 'raw', 'masks')
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
os.makedirs(WEIGHTS_DIR, exist_ok=True)

EPOCHS = 80
BATCH_SIZE = 4  # 你的报告里写的 batch size 4
LR = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train():
    print(f"🚀 正在使用设备: {DEVICE}")
    
    # 1. 准备数据
    train_transform, val_transform = get_transforms(image_size=256)
    train_dataset = ISICDataset(TRAIN_CSV, IMG_DIR, MASK_DIR, transform=train_transform)
    val_dataset = ISICDataset(VAL_CSV, IMG_DIR, MASK_DIR, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 2. 初始化模型、损失函数、优化器
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    criterion = BCEDiceLoss().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # 余弦退火学习率策略
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # 混合精度训练 (节省显存，加速训练)
    scaler = GradScaler()
    
    best_val_dice = 0.0
    patience_counter = 0
    early_stop_patience = 10 # 连续10个epoch不提升则早停
    
    # 3. 开始训练循环
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        # 使用 tqdm 显示进度条
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        for images, masks in pbar:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            
            # 混合精度前向传播
            with autocast():
                logits = model(images)
                loss = criterion(logits, masks)
                
            # 反向传播与优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        # 更新学习率
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)
        
        # 4. 验证集评估
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Valid]"):
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                with autocast():
                    logits = model(images)
                    loss = criterion(logits, masks)
                    
                val_loss += loss.item()
                dice, iou = calculate_dice_iou(logits, masks)
                val_dice += dice
                val_iou += iou
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        avg_val_iou = val_iou / len(val_loader)
        
        # 5. 打印结果并保存最优模型
        print(f"\n📊 Epoch {epoch+1} 总结:")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Val Dice: {avg_val_dice:.4f} | Val IoU: {avg_val_iou:.4f}")
        
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            # 保存最优模型权重 (你开题报告要求的)
            save_path = os.path.join(WEIGHTS_DIR, 'best_unet.pth')
            torch.save(model.state_dict(), save_path)
            print(f"✅ 验证集 Dice 提升，最优模型已保存至 {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"⚠️ 验证集 Dice 未提升，早停计数: {patience_counter}/{early_stop_patience}")
            
        # 触发早停
        if patience_counter >= early_stop_patience:
            print("🛑 触发早停，停止训练。")
            break
            
if __name__ == '__main__':
    train()