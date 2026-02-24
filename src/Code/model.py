import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, DenseNet121_Weights

def _up_block(in_ch, out_ch):
    return nn.Sequential(
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class DenseNetUNetSeg(nn.Module):
    """
    DenseNet-121 U-Net for binary segmentation (RGB -> 1-channel mask).
    Returns logits by default (use BCEWithLogitsLoss). Set return_probs=True for sigmoid probs.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
        freeze_encoder: bool = False,
        memory_efficient: bool = True,  # kept for signature compatibility
    ):
        super().__init__()
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = densenet121(weights=weights)

        # Encoder parts
        self.initial_conv = backbone.features.conv0
        self.initial_bn   = backbone.features.norm0
        self.initial_relu = backbone.features.relu0
        self.initial_pool = backbone.features.pool0

        self.dense_block1 = backbone.features.denseblock1  # -> 256
        self.trans1       = backbone.features.transition1
        self.dense_block2 = backbone.features.denseblock2  # -> 512
        self.trans2       = backbone.features.transition2
        self.dense_block3 = backbone.features.denseblock3  # -> 1024
        self.trans3       = backbone.features.transition3
        self.dense_block4 = backbone.features.denseblock4  # -> 1024
        self.final_bn     = backbone.features.norm5

        # Adapt first conv if channels differ from 3
        if in_channels != 3:
            old_conv = self.initial_conv
            self.initial_conv = nn.Conv2d(
                in_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            # Reasonable init for grayscale
            if pretrained and in_channels == 1:
                with torch.no_grad():
                    self.initial_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)

        # Properly freeze only the encoder if requested
        if freeze_encoder:
            for m in [
                self.initial_conv, self.initial_bn, self.initial_relu, self.initial_pool,
                self.dense_block1, self.trans1, self.dense_block2, self.trans2,
                self.dense_block3, self.trans3, self.dense_block4, self.final_bn
            ]:
                for p in m.parameters():
                    p.requires_grad = False

        # Decoder (channel plan matches DenseNet-121 taps)
        # taps: e0:64, e1:256, e2:512, e3:1024, e4:1024
        self.up1 = _up_block(1024, 512)           # e4 -> 512
        self.up2 = _up_block(512 + 1024, 256)     # + e3
        self.up3 = _up_block(256 + 512, 128)      # + e2
        self.up4 = _up_block(128 + 256, 64)       # + e1
        self.up5 = _up_block(64 + 64, 32)         # + e0

        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

        self._init_decoder()

    def _init_decoder(self):
        for m in [self.up1, self.up2, self.up3, self.up4, self.up5]:
            for layer in m:
                if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.final_conv.weight)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def _forward_encoder(self, x):
        e0 = self.initial_conv(x)          # 64
        x  = self.initial_bn(e0)
        x  = self.initial_relu(x)
        x  = self.initial_pool(x)          # /2

        x  = self.dense_block1(x); e1 = x  # 256
        x  = self.trans1(x)                # /4

        x  = self.dense_block2(x); e2 = x  # 512
        x  = self.trans2(x)                # /8

        x  = self.dense_block3(x); e3 = x  # 1024
        x  = self.trans3(x)                # /16

        x  = self.dense_block4(x)
        e4 = self.final_bn(x)              # 1024, /16
        return e0, e1, e2, e3, e4

    def forward(self, x, return_probs: bool = False):
        e0, e1, e2, e3, e4 = self._forward_encoder(x)

        d1 = self.up1(e4)
        d1 = torch.cat([d1, F.interpolate(e3, size=d1.shape[2:], mode="bilinear", align_corners=False)], dim=1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, F.interpolate(e2, size=d2.shape[2:], mode="bilinear", align_corners=False)], dim=1)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, F.interpolate(e1, size=d3.shape[2:], mode="bilinear", align_corners=False)], dim=1)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, F.interpolate(e0, size=d4.shape[2:], mode="bilinear", align_corners=False)], dim=1)

        d5 = self.up5(d4)

        logits = self.final_conv(d5)   # (B,1,H,W) for out_channels=1
        if return_probs:
            return torch.sigmoid(logits)
        return logits  # preferred for BCEWithLogitsLoss

def DenseNet121UNetSeg(**kwargs):
    return DenseNetUNetSeg(**kwargs)

if __name__ == "__main__":
    model = DenseNetUNetSeg(in_channels=3, out_channels=1, pretrained=True)
    x = torch.randn(2, 3, 480, 640)
    with torch.no_grad():
        logits = model(x)                 # (B,1,H,W)
        probs  = torch.sigmoid(logits)    # 0..1
        preds  = (probs > 0.5).float()    # binary mask

    print("logits:", logits.shape, logits.dtype)
    print("probs:", probs.min().item(), probs.max().item())
    print("preds:", preds.unique())
