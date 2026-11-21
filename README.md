# 基于 Attention U-Net 的皮肤镜病灶图像分割

本仓库为本科毕业设计代码。

## 环境配置
- Python 3.10 (conda env: skinseg)
- PyTorch

## 目录结构
- `configs/`: 存放 yaml 配置文件
- `data/`: 存放数据（已加入 gitignore）
- `src/`: 核心代码
- `scripts/`: 运行脚本
- `system/`: PyQt5 演示系统
- `weights/`: 模型权重（已加入 gitignore）
- ### 权重文件说明
由于 GitHub 文件大小限制，训练好的模型权重文件未上传至仓库。
如需测试推理效果，请在项目根目录下创建 `weights` 文件夹，并将 `best_unet.pth` 放入其中即可运行 `main.py`。
