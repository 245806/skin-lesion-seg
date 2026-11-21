import sys
import os
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox, QComboBox)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
import torchvision.transforms as T

# 导入你的 Attention U-Net 模型
from src.models.attention_unet import AttentionUNet

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("皮肤病变分割系统 (Attention U-Net 完全版)")
        self.resize(1100, 650)
        
        # 0. 保存当前处理的图片路径，方便保存结果
        self.current_img_path = None
        self.current_pred_mask = None
        self.current_img_rgb = None
        
        # 1. 初始化 UI
        self.initUI()
        
        # 2. 加载模型
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AttentionUNet(in_channels=3, out_channels=1).to(self.device)
        
        weight_path = "weights/best_unet.pth" 
        
        try:
            self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
            self.model.eval()
            print("模型加载成功！")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", f"请检查权重文件路径是否正确！\n错误信息: {str(e)}")
            print(f"模型加载失败: {e}")

        # 3. 图像预处理
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def initUI(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 顶部操作区
        top_layout = QHBoxLayout()
        
        self.btn_import = QPushButton("导入图片")
        self.btn_import.clicked.connect(self.open_image)
        self.btn_import.setMinimumHeight(40)
        self.btn_import.setStyleSheet("font-size: 16px; background-color: #4CAF50; color: white;")
        
        # 下拉框切换显示模式
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["红色叠加显示", "纯掩码显示"])
        self.combo_mode.setMinimumHeight(40)
        self.combo_mode.currentIndexChanged.connect(self.update_display)
        
        self.btn_save = QPushButton("保存结果图")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setMinimumHeight(40)
        self.btn_save.setStyleSheet("font-size: 16px; background-color: #2196F3; color: white;")
        self.btn_save.setEnabled(False) # 初始不可用
        
        top_layout.addWidget(self.btn_import)
        top_layout.addWidget(self.combo_mode)
        top_layout.addWidget(self.btn_save)
        main_layout.addLayout(top_layout)

        # 图片显示区
        image_layout = QHBoxLayout()
        
        self.label_original = QLabel("原图")
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setStyleSheet("border: 2px dashed #aaa; font-size: 20px; color: #aaa;")
        self.label_original.setMinimumSize(500, 500)
        
        self.label_result = QLabel("分割结果")
        self.label_result.setAlignment(Qt.AlignCenter)
        self.label_result.setStyleSheet("border: 2px dashed #aaa; font-size: 20px; color: #aaa;")
        self.label_result.setMinimumSize(500, 500)
        
        image_layout.addWidget(self.label_original)
        image_layout.addWidget(self.label_result)
        main_layout.addLayout(image_layout)
        
        # 底部显示评估指标
        self.label_metrics = QLabel("等待输入图片...")
        self.label_metrics.setStyleSheet("font-size: 16px; font-weight: bold; color: #333; padding: 10px;")
        self.label_metrics.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.label_metrics)

    def open_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg *.bmp)", options=options)
        
        if file_path:
            self.process_image(file_path)

    def process_image(self, file_path):
        self.current_img_path = file_path
        img = cv2.imread(file_path)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片！")
            return
        
        self.current_img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.display_image(self.current_img_rgb, self.label_original)

        # 模型推理
        with torch.no_grad():
            input_tensor = self.transform(self.current_img_rgb).unsqueeze(0).to(self.device)
            output = self.model(input_tensor)
            
            if isinstance(output, tuple): output = output[0]
                
            pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
            pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
            # 调整回原图尺寸
            self.current_pred_mask = cv2.resize(pred_mask, (self.current_img_rgb.shape[1], self.current_img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

            # 计算 Dice 和 IoU (需要真实的 Mask)
            self.calculate_metrics(file_path)
            
            # 更新显示
            self.update_display()
            self.btn_save.setEnabled(True)

    def calculate_metrics(self, file_path):
        # 🚨 这里需要根据你的数据集实际路径规则进行修改！
        # 假设图片名字是 ISIC_xxx.jpg，对应的 mask 名字是 ISIC_xxx_segmentation.png
        base_name = os.path.basename(file_path).split('.')[0]
        mask_path = os.path.join("data/raw/masks", base_name + "_segmentation.png") 
        
        if not os.path.exists(mask_path):
            self.label_metrics.setText("未找到真实 Mask，无法计算 Dice 和 IoU。")
            self.label_metrics.setStyleSheet("font-size: 16px; font-weight: bold; color: orange; padding: 10px;")
            return

        # 读取真实 mask 并二值化
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (self.current_img_rgb.shape[1], self.current_img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_mask = (gt_mask > 127).astype(np.uint8) * 1
        pred_mask_bin = (self.current_pred_mask > 127).astype(np.uint8) * 1

        # 计算 Dice 和 IoU
        intersection = np.sum(gt_mask * pred_mask_bin)
        dice = (2. * intersection) / (np.sum(gt_mask) + np.sum(pred_mask_bin) + 1e-6)
        union = np.sum(gt_mask) + np.sum(pred_mask_bin) - intersection
        iou = intersection / (union + 1e-6)

        # 更新 UI 显示
        self.label_metrics.setText(f"✅ 当前图片评估指标 -> Dice: {dice:.4f} | IoU: {iou:.4f}")
        self.label_metrics.setStyleSheet("font-size: 16px; font-weight: bold; color: #4CAF50; padding: 10px;")

    def update_display(self):
        if self.current_img_rgb is None or self.current_pred_mask is None:
            return

        mode = self.combo_mode.currentText()
        if mode == "红色叠加显示":
            result_img = self.current_img_rgb.copy()
            result_img[self.current_pred_mask == 255] = [255, 0, 0] 
            overlayed = cv2.addWeighted(self.current_img_rgb, 0.6, result_img, 0.4, 0)
            self.display_image(overlayed, self.label_result)
        else:
            # 纯掩码模式：黑白图
            mask_rgb = cv2.cvtColor(self.current_pred_mask, cv2.COLOR_GRAY2RGB)
            self.display_image(mask_rgb, self.label_result)

    def save_result(self):
        if self.current_pred_mask is None:
            return
        
        # 保存红色的叠加图
        result_img = self.current_img_rgb.copy()
        result_img[self.current_pred_mask == 255] = [255, 0, 0] 
        overlayed = cv2.addWeighted(self.current_img_rgb, 0.6, result_img, 0.4, 0)
        
        save_path, _ = QFileDialog.getSaveFileName(self, "保存结果图", "result.png", "PNG Files (*.png);;JPG Files (*.jpg)")
        if save_path:
            # 因为cv2保存是BGR，我们上面处理的是RGB，所以要转一下
            cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))
            QMessageBox.information(self, "成功", "结果图已保存！")

    def display_image(self, img_array, label_widget):
        h, w, ch = img_array.shape
        bytes_per_line = ch * w
        q_img = QImage(img_array.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        scaled_pixmap = pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label_widget.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())