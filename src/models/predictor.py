"""
Canlı Kamera (Webcam) için Birleşik PyTorch CNN Çıkarım (Inference) Sınıfı
--------------------------------------------------------------------------
Hem Model 1 (BaselineCoordCNN) hem de Model 2 (EncoderDecoderHeatmapCNN) ağırlık
dosyalarını (.pth) otomatik tanır, RTX 4050 GPU üzerinde gerçek zamanlı çalıştırır.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
import torch

from src.data.mpii_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.models.baseline_cnn import BaselineCoordCNN
from src.models.heatmap_cnn import EncoderDecoderHeatmapCNN, decode_heatmaps_soft_argmax


class ArmPosePredictor:
    """Eğitilmiş CNN modeliyle tek bir ROI karesinden (Omuz, Dirsek, Bilek) koordinatlarını tahmin eder."""

    def __init__(self, checkpoint_path: Path | str, device: Optional[str] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Model ağırlık dosyası bulunamadı: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        self.arch: str = ckpt.get("arch", "heatmap")
        self.image_size: int = int(ckpt.get("image_size", 256))
        self.last_side: str = "R"
        self.last_heatmap: Optional[np.ndarray] = None  # (64, 64) birleşik ısı haritası
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if self.arch == "baseline":
            self.model = BaselineCoordCNN(num_joints=3, pretrained=False)
        else:
            self.model = EncoderDecoderHeatmapCNN(num_joints=3, pretrained=False)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def _preprocess_rgb(self, rgb_img: np.ndarray, enhance_lighting: bool = False) -> np.ndarray:
        resized = cv2.resize(rgb_img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if enhance_lighting:
            # Ters ışıkta (arka tavan lambası varken) karanlık kalan kolu belirginleştir
            lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self._clahe.apply(l_ch)
            resized = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        img_norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(img_norm, (2, 0, 1))

    @staticmethod
    def _zoom_out_pad_rgb(rgb_img: np.ndarray, scale: float = 0.80) -> np.ndarray:
        """Kameraya yakın durulduğunda tüm üst vücut/kol kadraja sığsın diye görüntüyü %80 küçültüp kenarları doldurur."""
        h, w = rgb_img.shape[:2]
        nw, nh = int(round(w * scale)), int(round(h * scale))
        small = cv2.resize(rgb_img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (w - nw) // 2
        pad_y = (h - nh) // 2
        return cv2.copyMakeBorder(
            small,
            pad_y,
            h - nh - pad_y,
            pad_x,
            w - nw - pad_x,
            borderType=cv2.BORDER_REPLICATE,
        )

    @torch.inference_mode()
    def predict_on_mirrored_frame(
        self,
        mirrored_bgr_frame: np.ndarray,
        roi_box: Tuple[int, int, int, int],
        arm_side: str = "AUTO",
        enhance_lighting: bool = False,
        multi_scale: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Aynalanmış (mirrored) kamera görüntüsündeki ROI kutusunu alır:
          - arm_side == "AUTO": Hem Sağ Kol hem Sol Kol yönünü test eder.
          - multi_scale == True: Hem normal (1.0x) hem yakın mesafe için küçültülmüş (0.80x)
            ölçeği değerlendirip en yüksek ısı haritası güvenini seçer.
          - enhance_lighting == True: CLAHE ile ters ışık/gölge dengelemesi uygular.
        """
        x1, y1, x2, y2 = roi_box
        roi_w = x2 - x1
        roi_h = y2 - y1

        crop_mirrored = mirrored_bgr_frame[y1:y2, x1:x2]
        crop_mir_rgb = cv2.cvtColor(crop_mirrored, cv2.COLOR_BGR2RGB)
        crop_unmir_rgb = cv2.flip(crop_mir_rgb, 1)

        use_amp = self.device.type == "cuda"

        if self.arch == "baseline":
            batch_np = self._preprocess_rgb(crop_unmir_rgb, enhance_lighting)[None, ...]
            tensor = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                coords_np = self.model(tensor)[0].float().cpu().numpy().astype(np.float64)
            coords_np[:, 0] = 1.0 - coords_np[:, 0]
            self.last_side = "R"
            self.last_heatmap = None
            mean_conf = 1.0
        else:
            # Adaylar listesi: (tensor_chw, side_tag, is_flipped_back_needed, zoom_scale)
            candidates = []
            scales = (1.0, 0.80) if multi_scale else (1.0,)

            for sc in scales:
                if arm_side in ("AUTO", "R"):
                    img_r = crop_unmir_rgb if sc == 1.0 else self._zoom_out_pad_rgb(crop_unmir_rgb, sc)
                    candidates.append((self._preprocess_rgb(img_r, enhance_lighting), "R", True, sc))
                if arm_side in ("AUTO", "L"):
                    img_l = crop_mir_rgb if sc == 1.0 else self._zoom_out_pad_rgb(crop_mir_rgb, sc)
                    candidates.append((self._preprocess_rgb(img_l, enhance_lighting), "L", False, sc))

            batch_np = np.stack([c[0] for c in candidates], axis=0)
            tensor = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                heatmaps = self.model(tensor).float()
                coords_t, conf_t = decode_heatmaps_soft_argmax(heatmaps)

            confs = [float(conf_t[i].mean().item()) for i in range(len(candidates))]
            # Histerezis: sunum sırasında sağ/sol yönünün anlık değişmesini önle
            scored = [
                c + (0.12 if candidates[i][1] == self.last_side else 0.0)
                for i, c in enumerate(confs)
            ]
            best_idx = int(np.argmax(scored))

            _, best_side, flip_x, best_scale = candidates[best_idx]
            mean_conf = confs[best_idx]
            self.last_side = best_side

            coords_np = coords_t[best_idx].cpu().numpy().astype(np.float64)
            # Eğer 0.80x zoom-out seçildiyse koordinatı orijinal 1.0x ROI çerçevesine geri aç
            if best_scale != 1.0:
                coords_np = (coords_np - 0.5) / best_scale + 0.5
                coords_np = np.clip(coords_np, 0.0, 1.0)
            if flip_x:
                coords_np[:, 0] = 1.0 - coords_np[:, 0]

            # Görselleştirme için birleşik ısı haritasını sakla
            hm_max = np.clip(heatmaps[best_idx].cpu().numpy().max(axis=0), 0.0, 1.0)
            if flip_x:
                hm_max = np.fliplr(hm_max)
            self.last_heatmap = hm_max

        pts_screen = np.zeros((3, 2), dtype=np.float64)
        pts_screen[:, 0] = x1 + coords_np[:, 0] * roi_w
        pts_screen[:, 1] = y1 + coords_np[:, 1] * roi_h
        return pts_screen, mean_conf
