import sys
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
import torchvision.transforms as T

# 导入你的 Attention U-Net 模型
# 注意：确保你的 attention_unet.py 在 models 文件夹下
from src.models.attention_unet import AttentionUNet

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("皮肤病变分割系统 (Attention U-Net)")
        self.resize(1000, 600)
        
        # 1. 初始化 UI
        self.initUI()
        
        # 2. 加载模型 (请确保权重文件路径正确)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AttentionUNet(in_channels=3, out_channels=1).to(self.device)
        
        # ⚠️⚠️ 注意：这里修改为你的权重路径 ⚠️⚠️
        weight_path = "weights/best_unet.pth" 
        
        try:
            # 如果你的权重文件保存了完整的 checkpoint（包含 epoch 等信息），用下面这行：
            # self.model.load_state_dict(torch.load(weight_path, map_location=self.device)['model_state_dict'])
            # 如果只是单纯的 state_dict：
            self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
            self.model.eval()
            print("模型加载成功！")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", f"请检查权重文件路径是否正确！\n错误信息: {str(e)}")
            print(f"模型加载失败: {e}")

        # 3. 定义图像预处理
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # 使用 ImageNet 均值和方差
        ])

    def initUI(self):
        # 主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 顶部按钮区
        btn_layout = QHBoxLayout()
        self.btn_import = QPushButton("导入图片")
        self.btn_import.clicked.connect(self.open_image)
        self.btn_import.setMinimumHeight(40)
        self.btn_import.setStyleSheet("font-size: 16px; background-color: #4CAF50; color: white;")
        
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_import)
        btn_layout.addStretch()
        main_layout.addLayout(btn_layout)

        # 图片显示区
        image_layout = QHBoxLayout()
        
        # 原图显示
        self.label_original = QLabel("原图")
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setStyleSheet("border: 2px dashed #aaa; font-size: 20px; color: #aaa;")
        self.label_original.setMinimumSize(400, 400)
        
        # 结果图显示
        self.label_result = QLabel("分割结果")
        self.label_result.setAlignment(Qt.AlignCenter)
        self.label_result.setStyleSheet("border: 2px dashed #aaa; font-size: 20px; color: #aaa;")
        self.label_result.setMinimumSize(400, 400)
        
        image_layout.addWidget(self.label_original)
        image_layout.addWidget(self.label_result)
        
        main_layout.addLayout(image_layout)

    def open_image(self):
        # 打开文件对话框
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg *.bmp)", options=options)
        
        if file_path:
            self.process_image(file_path)

    def process_image(self, file_path):
        # 1. 读取图片
        img = cv2.imread(file_path)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片！")
            return
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 在 UI 上显示原图
        self.display_image(img_rgb, self.label_original)

        # 2. 模型推理
        with torch.no_grad():
            # 预处理
            input_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
            
            # 预测
            output = self.model(input_tensor)
            
            # 处理输出 (假设输出是 logits，没有经过 Sigmoid)
            if isinstance(output, tuple): # 兼容某些输出为元组的情况
                output = output[0]
                
            pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
            
            # 阈值化生成二值掩码
            pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
            
            # 调整回原图尺寸
            pred_mask = cv2.resize(pred_mask, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            # 3. 可视化叠加
            # 这里我们生成一个带有红色半透明遮罩的图像
            result_img = img_rgb.copy()
            result_img[pred_mask == 255] = [255, 0, 0] # 红色遮罩
            overlayed = cv2.addWeighted(img_rgb, 0.6, result_img, 0.4, 0)

            # 在 UI 上显示结果
            self.display_image(overlayed, self.label_result)

    def display_image(self, img_array, label_widget):
        # 将 numpy 数组转换为 QPixmap 并显示在 QLabel 上
        h, w, ch = img_array.shape
        bytes_per_line = ch * w
        q_img = QImage(img_array.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        # 缩放以适应 QLabel
        scaled_pixmap = pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label_widget.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())