"""
Model 2 (Önerilen): Encoder-Decoder 2D Heatmap (Isı Haritası) CNN Mimarisi
--------------------------------------------------------------------------
Literatür referansı: Xiao et al., "Simple Baselines for Human Pose Estimation and Tracking" (ECCV).
Mimari:
  - Encoder: ResNet18 evrişim omurgası (256x256x3 -> 8x8x512)
  - Decoder: 3 adet Ardışık Transposed Convolution (Deconvolution: ConvTranspose2d + BN + ReLU)
             8x8 -> 16x16 -> 32x32 -> 64x64 uzamsal çözünürlük geri kazanımı
  - Çıktı  : Her eklem için (64x64) boyutunda 2B Gauss olasılık ısı haritası -> (B, 3, 64, 64)
  - Koordinat Çözümleme: Sub-pixel yerel komşuluk ağırlıklı ortalama (Soft-Argmax / Taylor iyileştirmesi)
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class EncoderDecoderHeatmapCNN(nn.Module):
    """ResNet18 Encoder + 3x Deconvolution Decoder ile 2D Eklem Isı Haritası üreten CNN."""

    def __init__(self, num_joints: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        self.num_joints = num_joints

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        enc = resnet18(weights=weights)

        # Encoder Katmanları (256x256 -> 8x8, 512 kanal)
        self.encoder = nn.Sequential(
            enc.conv1,
            enc.bn1,
            enc.relu,
            enc.maxpool,
            enc.layer1,
            enc.layer2,
            enc.layer3,
            enc.layer4,
        )

        # Decoder: 3 adet Deconv (ConvTranspose2d) bloğu -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.decoder = nn.Sequential(
            self._make_deconv_block(512, 256),
            self._make_deconv_block(256, 256),
            self._make_deconv_block(256, 128),
        )

        # Son 1x1 evrişim ile her eklem için 64x64 ısı haritası üretimi
        self.head = nn.Conv2d(128, num_joints, kernel_size=1, stride=1, padding=0)
        self._init_decoder_weights()

    @staticmethod
    def _make_deconv_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_ch,
                out_ch,
                kernel_size=4,
                stride=2,
                padding=1,
                output_padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _init_decoder_weights(self) -> None:
        for m in self.decoder.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        nn.init.normal_(self.head.weight, std=0.001)
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Girdi : x -> (B, 3, 256, 256)
        Çıktı : heatmaps -> (B, num_joints, 64, 64)
        """
        feat = self.encoder(x)
        up = self.decoder(feat)
        return self.head(up)


def decode_heatmaps_soft_argmax(
    heatmaps: torch.Tensor,
    beta: float = 18.0,
    window_radius: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    (B, J, H, W) boyutundaki 2D ısı haritalarından tepe noktası (argmax) etrafındaki
    (2*r+1)x(2*r+1) yerel komşulukta Soft-Argmax uygulayarak alt-piksel (sub-pixel)
    hassasiyetinde [0, 1] normalize (x, y) koordinatlarını ve güven skorunu çıkarır.
    Yerel pencere sayesinde düşük güvenli karelerde koordinatlar merkeze çökmez.
    """
    b, j, h, w = heatmaps.shape
    flat = heatmaps.view(b, j, -1)

    max_vals, max_idx = flat.max(dim=-1)
    conf = torch.clamp(max_vals, 0.0, 1.5)

    peak_y = max_idx // w  # (B, J)
    peak_x = max_idx % w   # (B, J)

    # Sadece tepe noktası etrafındaki yerel pencereyi maskele
    ys_grid = torch.arange(h, device=heatmaps.device).view(1, 1, h, 1)
    xs_grid = torch.arange(w, device=heatmaps.device).view(1, 1, 1, w)
    local_mask = (
        (torch.abs(ys_grid - peak_y.view(b, j, 1, 1)) <= window_radius)
        & (torch.abs(xs_grid - peak_x.view(b, j, 1, 1)) <= window_radius)
    )

    masked_logits = torch.where(
        local_mask,
        heatmaps * beta,
        torch.full_like(heatmaps, -1e4),
    )
    probs = F.softmax(masked_logits.view(b, j, -1), dim=-1).view(b, j, h, w)

    xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=heatmaps.device, dtype=heatmaps.dtype)
    ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=heatmaps.device, dtype=heatmaps.dtype)

    exp_x = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
    exp_y = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)

    coords_norm = torch.stack([exp_x, exp_y], dim=-1)  # (B, J, 2) in [0, 1]
    return coords_norm, conf
