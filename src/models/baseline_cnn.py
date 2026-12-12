"""
Model 1 (Baseline): Doğrudan Koordinat Regresyonu Yapan CNN Mimarisi
--------------------------------------------------------------------
Mimari:
  - Omurga (Backbone): MobileNetV2 evrişim katmanları (256x256x3 -> 8x8x1280)
  - Regresyon Başlığı (Head): Uzamsal sıkıştırma (Conv 1x1 + Adaptive Pool) + Fully Connected katmanlar
  - Çıktı: Doğrudan [0, 1] aralığına normalize edilmiş (3, 2) boyutunda (x, y) eklem koordinatları
           (Sağ Omuz, Sağ Dirsek, Sağ Bilek -> 3 eklem x 2 = 6 sayı)
  - Kayıp Fonksiyonu: Smooth L1 Loss (Huber Loss)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class BaselineCoordCNN(nn.Module):
    """256x256 RGB görüntüden doğrudan 3 eklemin normalize (x, y) koordinatlarını tahmin eden Baseline CNN."""

    def __init__(self, num_joints: int = 3, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        self.num_joints = num_joints

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features  # Çıktı: (B, 1280, 8, 8) @ 256x256 giriş için

        # Uzamsal konumu korumak için 1x1 Conv ile kanalı düşürüp 4x4 ızgara üzerinden FC katmanına bağla
        self.spatial_reduce = nn.Sequential(
            nn.Conv2d(1280, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # (B, 256, 4, 4) -> 4096 özellik (uzamsal ızgarayı korur!)
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_joints * 2),
            nn.Sigmoid(),  # Koordinatları [0, 1] aralığında sınırlar
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Girdi : x -> (B, 3, 256, 256) normalize RGB tensör
        Çıktı : coords -> (B, num_joints, 2), [0.0, 1.0] aralığında (x, y)
        """
        feat = self.features(x)
        feat = self.spatial_reduce(feat)
        out = self.regressor(feat)
        return out.view(-1, self.num_joints, 2)
