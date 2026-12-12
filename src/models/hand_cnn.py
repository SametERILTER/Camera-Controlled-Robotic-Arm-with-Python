"""
El Durumu (Açık El / Yumruk) Sınıflandırma Modülü — Kıskaç Kontrolü
------------------------------------------------------------------
Hazır iskelet kütüphanesi (MediaPipe vb.) kullanmadan, kendi Heatmap CNN'imizin
bulduğu Dirsek (P_d) ve Bilek (P_b) noktalarından el bölgesini (Hand ROI) keser
ve hafif bir MobileNetV2 ikili sınıflandırıcı ile kıskaç durumunu tahmin eder.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.data.mpii_dataset import IMAGENET_MEAN, IMAGENET_STD


def extract_hand_roi(
    bgr_frame: np.ndarray,
    elbow_xy: Tuple[float, float] | np.ndarray,
    wrist_xy: Tuple[float, float] | np.ndarray,
    out_size: int = 96,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Dirsek -> Bilek vektörü boyunca bileğin biraz ilerisindeki el merkezini bulur,
    geniş kare el bölgesini keser ve out_size x out_size (varsayılan 96x96) BGR görsel döndürür.
    """
    h, w = bgr_frame.shape[:2]
    p_d = np.asarray(elbow_xy, dtype=np.float64)
    p_b = np.asarray(wrist_xy, dtype=np.float64)

    v = p_b - p_d
    forearm_len = float(np.linalg.norm(v))
    if forearm_len < 15.0:
        unit_v = np.array([0.0, -1.0], dtype=np.float64)
        forearm_len = 80.0
    else:
        unit_v = v / forearm_len

    # El merkezi: bilek noktasını merkeze alıp hafifçe yukarı (-y) ve ön kol yönüne kaydır
    # (Yana aşırı kaymayı önlemek için vektör katkısı 0.18 ile sınırlı tutulur)
    hand_center = p_b + 0.18 * v + np.array([0.0, -24.0], dtype=np.float64)
    # Geniş kare kutu (en az 250x250 piksel) ki tüm el ve parmaklar her açıdan rahatça sığsın
    half_box = max(0.85 * forearm_len, 125.0)

    x1 = int(round(hand_center[0] - half_box))
    y1 = int(round(hand_center[1] - half_box))
    side = max(int(round(half_box * 2.0)), 250)
    x2 = x1 + side
    y2 = y1 + side

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        padded = cv2.copyMakeBorder(bgr_frame, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REFLECT_101)
        crop = padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
    else:
        crop = bgr_frame[y1:y2, x1:x2]

    hand_resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    clamped_box = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
    return hand_resized, clamped_box


class HandGripperCNN(nn.Module):
    """96x96 El ROI görselinden Açık El (1) vs Yumruk/Kapalı El (0) tahmini yapan hafif CNN."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(1280, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pool(self.features(x))
        return self.classifier(feat).squeeze(-1)  # (B,) logit


class HandGripperPredictor:
    """Canlı kamera için son N kare ortalaması + histerezis destekli el durumu tahmincisi."""

    def __init__(self, checkpoint_path: Path | str, device: Optional[str] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"El CNN model dosyası bulunamadı: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        self.image_size: int = int(ckpt.get("image_size", 96))

        self.model = HandGripperCNN(pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self._prob_hist: Deque[float] = deque(maxlen=5)
        self.is_open: bool = True

    def reset(self) -> None:
        self._prob_hist.clear()
        self.is_open = True

    @torch.inference_mode()
    def predict(self, hand_bgr: np.ndarray) -> Tuple[bool, float]:
        """96x96 el görselinden (kiskac_acik_mi, acik_olasiligi) döndürür."""
        rgb = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).unsqueeze(0).to(self.device)

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
            logit = self.model(tensor)
            prob_open = float(torch.sigmoid(logit).item())

        self._prob_hist.append(prob_open)
        smooth_prob = float(np.mean(self._prob_hist))

        # Histerezis: açık <-> kapalı geçişinde titremeyi önler
        if self.is_open and smooth_prob < 0.30:
            self.is_open = False
        elif not self.is_open and smooth_prob > 0.70:
            self.is_open = True

        return self.is_open, smooth_prob
