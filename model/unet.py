import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 1. 辅助模块：把时间 t 变成向量
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# 2. 核心 U-Net
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 3
        down_channels = [64, 128, 256] 
        time_emb_dim = 32

        # 时间嵌入 (偷懒版或公式版都行，这里保留你的原始逻辑)
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # --- 下采样 (Encoder) ---
        # 64x64 -> 32x32
        self.conv1 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        self.down1 = nn.Conv2d(down_channels[0], down_channels[0], 4, stride=2, padding=1)
        
        # 32x32 -> 16x16
        self.conv2 = nn.Conv2d(down_channels[0], down_channels[1], 3, padding=1)
        self.down2 = nn.Conv2d(down_channels[1], down_channels[1], 4, stride=2, padding=1)

        # 16x16 -> 8x8
        self.conv3 = nn.Conv2d(down_channels[1], down_channels[2], 3, padding=1)
        self.down3 = nn.Conv2d(down_channels[2], down_channels[2], 4, stride=2, padding=1)

        # --- 瓶颈层 8x8 ---
        self.bot1 = nn.Conv2d(down_channels[2], down_channels[2]*2, 3, padding=1)
        self.bot2 = nn.Conv2d(down_channels[2]*2, down_channels[2]*2, 3, padding=1)
        self.bot3 = nn.Conv2d(down_channels[2]*2, down_channels[2], 3, padding=1)

        # --- 上采样 (Decoder) --- 
        # !!! 重点修改了下面这几行 !!!

        # Up 1: 8x8 -> 16x16
        self.up1 = nn.ConvTranspose2d(down_channels[2], down_channels[1], 4, 2, 1)
        # 修正：输入通道 = 上采样的(128) + 跳跃连接x3的(256) = 384
        self.conv_up1 = nn.Conv2d(down_channels[1] + down_channels[2], down_channels[1], 3, padding=1)

        # Up 2: 16x16 -> 32x32
        self.up2 = nn.ConvTranspose2d(down_channels[1], down_channels[0], 4, 2, 1)
        # 修正：输入通道 = 上采样的(64) + 跳跃连接x2的(128) = 192
        self.conv_up2 = nn.Conv2d(down_channels[0] + down_channels[1], down_channels[0], 3, padding=1)

        # Up 3: 32x32 -> 64x64
        self.up3 = nn.ConvTranspose2d(down_channels[0], down_channels[0], 4, 2, 1)
        # 修正：输入通道 = 上采样的(64) + 跳跃连接x1的(64) = 128
        self.conv_up3 = nn.Conv2d(down_channels[0] + down_channels[0], down_channels[0], 3, padding=1)

        # --- 输出层 ---
        self.out_layer = nn.Conv2d(down_channels[0], image_channels, 1)

    def forward(self, x, t):
        # 这里的 forward 代码逻辑不用动，保持原样即可
        t = self.time_mlp(t)
        t = t[(..., ) + (None, ) * 2]

        x1 = self.conv1(x) 
        p1 = self.down1(F.relu(x1))

        x2 = self.conv2(p1)
        p2 = self.down2(F.relu(x2))

        x3 = self.conv3(p2)
        p3 = self.down3(F.relu(x3))

        x_bot = F.relu(self.bot1(p3))
        x_bot = F.relu(self.bot2(x_bot))
        x_bot = F.relu(self.bot3(x_bot))

        x_up1 = self.up1(x_bot)
        # 下面这行会拼接产生 384 通道，现在 conv_up1 能处理它了！
        x_up1 = torch.cat([x_up1, x3], dim=1) 
        x_up1 = F.relu(self.conv_up1(x_up1))

        x_up2 = self.up2(x_up1)
        x_up2 = torch.cat([x_up2, x2], dim=1)
        x_up2 = F.relu(self.conv_up2(x_up2))

        x_up3 = self.up3(x_up2)
        x_up3 = torch.cat([x_up3, x1], dim=1)
        x_up3 = F.relu(self.conv_up3(x_up3))

        out = self.out_layer(x_up3)
        return out