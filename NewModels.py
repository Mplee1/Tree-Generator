import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionModel(nn.Module):
    def __init__(self, T, in_channels=3, out_channels=3):
        super(DiffusionModel, self).__init__()
        
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        
        self.middle = self.conv_block(256, 512)
        
        self.upconv3 = self.upconv_block(512, 256)
        self.up3 = self.conv_block(512, 256)
        self.upconv2 = self.upconv_block(256, 128)
        self.up2 = self.conv_block(256, 128)
        self.upconv1 = self.upconv_block(128, 64)
        self.up1 = self.conv_block(128, 64)
        
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2)
        self.embedding = nn.Embedding(T, 512)
        
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, t):
        # Time embedding
        t = self.embedding(t).unsqueeze(-1).unsqueeze(-1)  # Shape: [batch_size, 1024, 1, 1]
        
        # Encoder
        e1 = self.encoder1(x)          # [batch_size, 64, H, W]
        e2 = self.encoder2(self.pool(e1))  # [batch_size, 128, H/2, W/2]
        e3 = self.encoder3(self.pool(e2))  # [batch_size, 256, H/4, W/4]
        
        # Bottleneck
        m = self.middle(self.pool(e3))    # [batch_size, 512, H/8, W/8]
        m = m + t  # Add time embedding
        
        # Decoder
        d3 = self.upconv3(m)  # [batch_size, 256, H/4, W/4]
        d3 = torch.cat([d3, e3], dim=1)  # Skip connection
        d3 = self.up3(d3) # [batch_size, 256, H/4, W/4]
        
        d2 = self.upconv2(d3)  # [batch_size, 128, H/2, W/2]
        d2 = torch.cat([d2, e2], dim=1)  # Skip connection
        d2 = self.up2(d2)  # [batch_size, 128, H/2, W/2]
        
        d1 = self.upconv1(d2)  # [batch_size, 64, H, W]
        d1 = torch.cat([d1, e1], dim=1)  # Skip connection
        d1 = self.up1(d1)  # [batch_size, 64, H, W]
        
        out = self.final_conv(d1)  # [batch_size, out_channels, H, W]
        return out