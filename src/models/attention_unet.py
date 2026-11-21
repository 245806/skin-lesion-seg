# models/attention_unet.py
import torch
import torch.nn as nn

class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        # F_g: 门控信号的通道数 (来自粗尺度)
        # F_l: 跳跃连接的通道数 (来自细尺度)
        # F_int: 中间层的通道数
        
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        # g: 门控信号 (Decoder部分上采样后的特征)
        # x: 跳跃连接特征 (Encoder部分同尺度的特征)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi # 将注意力权重乘到跳跃连接特征上

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(AttentionUNet, self).__init__()
        
        # 编码器 (Encoder)
        self.conv1 = self.double_conv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = self.double_conv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv3 = self.double_conv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.conv4 = self.double_conv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # 瓶颈层 (Bottleneck)
        self.conv5 = self.double_conv(512, 1024)
        
        # 解码器 (Decoder) + 注意力门控
        self.up6 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.att6 = AttentionBlock(F_g=512, F_l=512, F_int=256)
        self.conv6 = self.double_conv(1024, 512)
        
        self.up7 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att7 = AttentionBlock(F_g=256, F_l=256, F_int=128)
        self.conv7 = self.double_conv(512, 256)
        
        self.up8 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att8 = AttentionBlock(F_g=128, F_l=128, F_int=64)
        self.conv8 = self.double_conv(256, 128)
        
        self.up9 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att9 = AttentionBlock(F_g=64, F_l=64, F_int=32)
        self.conv9 = self.double_conv(128, 64)
        
        # 输出层
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def double_conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        c1 = self.conv1(x)
        p1 = self.pool1(c1)
        
        c2 = self.conv2(p1)
        p2 = self.pool2(c2)
        
        c3 = self.conv3(p2)
        p3 = self.pool3(c3)
        
        c4 = self.conv4(p3)
        p4 = self.pool4(c4)
        
        # Bottleneck
        c5 = self.conv5(p4)
        
        # Decoder with Attention
        up_6 = self.up6(c5)
        att_6 = self.att6(g=up_6, x=c4) # 注意：这里是 Attention 核心
        merge6 = torch.cat([up_6, att_6], dim=1)
        c6 = self.conv6(merge6)
        
        up_7 = self.up7(c6)
        att_7 = self.att7(g=up_7, x=c3)
        merge7 = torch.cat([up_7, att_7], dim=1)
        c7 = self.conv7(merge7)
        
        up_8 = self.up8(c7)
        att_8 = self.att8(g=up_8, x=c2)
        merge8 = torch.cat([up_8, att_8], dim=1)
        c8 = self.conv8(merge8)
        
        up_9 = self.up9(c8)
        att_9 = self.att9(g=up_9, x=c1)
        merge9 = torch.cat([up_9, att_9], dim=1)
        c9 = self.conv9(merge9)
        
        # Output
        out = self.final_conv(c9)
        return out