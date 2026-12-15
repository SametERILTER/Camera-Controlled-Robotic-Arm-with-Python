r"""
Canlı Kamera + Kinematik + EMA Filtresi + 3D Robot Kol Entegrasyonu (canli_demo.py)
-----------------------------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe canli_demo.py

Akış (30-60 FPS):
  1. OpenCV laptop kamerasından (webcam) kareyi alır ve ortadaki ROI kutusunu işaretler.
  2. Aktif kaynağa göre (Fare Test İskeleti / Gürültülü Test / Eğitilmiş PyTorch CNN Modeli)
     3 anahtar noktayı elde eder: Omuz (P_o), Dirsek (P_d), Bilek (P_b).
  3. ArmKinematicsMapper ile (theta_taban, theta_omuz, theta_dirsek) açılarını hesaplar ve EMA uygular.
  4. RobotArmController (MODE="SIM" veya MODE="ARDUINO") ile 3D robot kolu eşzamanlı hareket ettirir.
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path
from typing import Literal, Optional, Tuple
import cv2
import numpy as np
import mujoco
import mujoco.viewer

from src.simulation.arm_controller import RobotArmController
from src.simulation.kinematics import ArmKinematicsMapper, KinematicResult


CAM_WIN = "Robot Kol Kontrol"
FRAME_W, FRAME_H = 960, 780
DEFAULT_ROI_SIZE = 676
TARGET_FPS = 30.0


def make_roi_box(roi_size: int) -> Tuple[int, int, int, int]:
    """Kare ROI çerçevesini üst ve alt bilgi bantları arasına tam sığacak şekilde ortalar."""
    max_fit = FRAME_H - 34 - 66 - 4
    size = int(np.clip(roi_size, 320, max_fit))
    x1 = (FRAME_W - size) // 2
    y1 = 34 + ((FRAME_H - 34 - 66 - size) // 2)
    return (x1, y1, x1 + size, y1 + size)


ROI_BOX = make_roi_box(DEFAULT_ROI_SIZE)
ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = ROI_BOX


def ik_to_result(ik: dict, flex_deg: float) -> KinematicResult:
    """IK eklem acilarini HUD'da gosterilecek KinematicResult yapisina cevirir."""
    return KinematicResult(
        base_yaw=ik["base_yaw"],
        shoulder_pitch=ik["shoulder_pitch"],
        elbow_pitch=ik["elbow_pitch"],
        wrist_pitch=ik["wrist_pitch"],
        servo_base_180=float(np.clip(ik["base_yaw"] + 90.0, 0.0, 180.0)),
        interior_elbow=180.0 - flex_deg,
        shoulder_elev=0.0,
        shoulder_roll=ik["shoulder_roll"],
    )


class InteractiveSkeletonState:
    """CNN modeli eğitilene kadar kamera üstünde fareyle oynatılabilen sanal kol iskeleti."""

    def __init__(self) -> None:
        self.l1 = 95.0   # Üst kol piksel uzunluğu (Sağ tık IK modu için)
        self.l2 = 90.0   # Ön kol piksel uzunluğu
        self.dragging_idx: Optional[int] = None
        self.right_drag: bool = False
        self.reset()

    def reset(self) -> None:
        cx = 0.5 * (ROI_X1 + ROI_X2)
        cy = 0.5 * (ROI_Y1 + ROI_Y2)
        self.points = np.array(
            [
                [cx - 35.0, cy - 35.0],  # 0: Omuz (P_o)
                [cx + 35.0, cy + 25.0],  # 1: Dirsek (P_d)
                [cx + 95.0, cy - 20.0],  # 2: Bilek (P_b)
            ],
            dtype=np.float64,
        )
        self.dragging_idx = None
        self.right_drag = False

    def solve_two_link_ik(self, target_xy: Tuple[float, float]) -> None:
        """Sağ tık basılıyken omuzu sabit tutup bileği hedefe götüren doğal 2-eklem ters kinematik."""
        p_o = self.points[0]
        tgt = np.array(target_xy, dtype=np.float64)
        d_vec = tgt - p_o
        dist = float(np.linalg.norm(d_vec))
        max_reach = self.l1 + self.l2 - 2.0
        min_reach = abs(self.l1 - self.l2) + 8.0

        if dist > max_reach:
            tgt = p_o + d_vec * (max_reach / max(dist, 1e-6))
            dist = max_reach
        elif dist < min_reach:
            if dist < 1e-4:
                d_vec = np.array([1.0, 0.0])
                dist = 1.0
            tgt = p_o + d_vec * (min_reach / dist)
            dist = min_reach

        # Kosinüs teoremi ile dirsek konumunu bul (dirsek doğal olarak aşağı yönlü kırılır)
        cos_a = np.clip((self.l1**2 + dist**2 - self.l2**2) / (2.0 * self.l1 * dist), -1.0, 1.0)
        angle_a = math.acos(float(cos_a))
        base_angle = math.atan2(tgt[1] - p_o[1], tgt[0] - p_o[0])

        # Görüntüde +y aşağı olduğu için +angle_a dirseği aşağı doğru büker
        elbow_angle = base_angle + angle_a
        self.points[1] = [
            p_o[0] + self.l1 * math.cos(elbow_angle),
            p_o[1] + self.l1 * math.sin(elbow_angle),
        ]
        self.points[2] = tgt

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        pt = np.array([float(np.clip(x, 15, FRAME_W - 15)), float(np.clip(y, 15, FRAME_H - 60))])

        if event == cv2.EVENT_LBUTTONDOWN:
            dists = np.linalg.norm(self.points - pt, axis=1)
            nearest = int(np.argmin(dists))
            if dists[nearest] < 45.0:
                self.dragging_idx = nearest
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging_idx is not None:
            self.points[self.dragging_idx] = pt
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging_idx = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.right_drag = True
            self.solve_two_link_ik((pt[0], pt[1]))
        elif event == cv2.EVENT_MOUSEMOVE and self.right_drag:
            self.solve_two_link_ik((pt[0], pt[1]))
        elif event == cv2.EVENT_RBUTTONUP:
            self.right_drag = False


def generate_auto_noisy_keypoints(t: float, rng: np.random.Generator, add_jitter: bool = True) -> np.ndarray:
    """
    Otomatik hareket eden sanal insan kolu + yapay CNN piksel titremesi üretir.
    EMA filtresinin (E tuşu) etkisini canlı test etmek için kullanılır.
    """
    cx = 0.5 * (ROI_X1 + ROI_X2)
    cy = 0.5 * (ROI_Y1 + ROI_Y2)

    p_o = np.array([cx - 45.0, cy - 40.0])
    # Kol açısını ve dirsek kırıklığını zamanla yumuşakça değiştir
    elev = math.radians(-25.0 + 45.0 * math.sin(t * 1.2))
    flex = math.radians(55.0 + 38.0 * math.cos(t * 1.7))
    horiz_scale = 0.75 + 0.35 * math.sin(t * 0.85)

    l1, l2 = 95.0 * horiz_scale, 90.0 * horiz_scale
    p_d = np.array([p_o[0] + l1 * math.cos(elev), p_o[1] - l1 * math.sin(elev)])
    fore_angle = elev + flex * 0.75
    p_b = np.array([p_d[0] + l2 * math.cos(fore_angle), p_d[1] - l2 * math.sin(fore_angle)])

    pts = np.stack([p_o, p_d, p_b], axis=0)
    if add_jitter:
        # Gerçekçi 1-3 piksellik kareler arası CNN tahmin titremesi
        pts = pts + rng.normal(0.0, 3.2, size=pts.shape)
    return pts


class KeypointStabilizer:
    """
    Sunum Zırhı: Ani omuz/kol sapmalarını ve 1-3 karelik arka plan sıçramalarını engeller.
      1. Anatomik uzunluk kontrolü (aşırı kısa veya kopuk kemik oranlarını eler)
      2. Sıçrama kapısı (tek karede >130 px ani ışınlanmayı reddeder; 4 kare üst üste gelirse kabul eder)
      3. Güven ağırlıklı 2D EMA yumuşatma
    """

    def __init__(self, max_jump_px: float = 130.0, persist_frames: int = 4) -> None:
        self.max_jump_px = max_jump_px
        self.persist_frames = persist_frames
        self.pts: Optional[np.ndarray] = None
        self._outlier_streak: int = 0

    def reset(self) -> None:
        self.pts = None
        self._outlier_streak = 0

    @staticmethod
    def _is_anatomically_valid(pts: np.ndarray) -> bool:
        l1 = float(np.linalg.norm(pts[1] - pts[0]))
        l2 = float(np.linalg.norm(pts[2] - pts[1]))
        if l1 < 18.0 or l2 < 18.0 or l1 > 420.0 or l2 > 420.0:
            return False
        ratio = max(l1, l2) / max(min(l1, l2), 1.0)
        return ratio <= 4.5

    def update(self, new_pts: np.ndarray, conf: float) -> Tuple[np.ndarray, bool]:
        if conf < 0.18 or not self._is_anatomically_valid(new_pts):
            self._outlier_streak = 0
            return (self.pts.copy() if self.pts is not None else new_pts.copy()), False

        if self.pts is None:
            self.pts = new_pts.copy()
            self._outlier_streak = 0
            return self.pts.copy(), True

        max_step = float(np.max(np.linalg.norm(new_pts - self.pts, axis=1)))
        if max_step > self.max_jump_px:
            self._outlier_streak += 1
            if self._outlier_streak < self.persist_frames:
                # Ani 1-3 karelik sapmayı yok say, önceki kararlı konumu koru
                return self.pts.copy(), True
            # Hareket gerçekten 4 kare devam ettiyse yumuşakça geçiş yap
            self._outlier_streak = 0
            alpha = 0.45
        else:
            self._outlier_streak = 0
            alpha = float(np.clip(0.22 + 0.50 * conf, 0.24, 0.65))

        self.pts = (1.0 - alpha) * self.pts + alpha * new_pts
        return self.pts.copy(), True


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    length: int = 24,
    thickness: int = 2,
) -> None:
    """Modern vizör tarzı köşe braketleri çizer."""
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def _draw_glass_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fill: Tuple[int, int, int] = (16, 20, 28),
    alpha: float = 0.72,
    border: Optional[Tuple[int, int, int]] = None,
    border_thickness: int = 1,
) -> None:
    """Yarı saydam koyu cam panel çizer."""
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2c <= x1c or y2c <= y1c:
        return
    roi = img[y1c:y2c, x1c:x2c]
    bg = np.full_like(roi, fill, dtype=np.uint8)
    cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0, dst=roi)
    if border is not None:
        cv2.rectangle(img, (x1c, y1c), (x2c - 1, y2c - 1), border, border_thickness, cv2.LINE_AA)


def draw_camera_hud(
    frame: np.ndarray,
    pts: np.ndarray,
    raw_kin: KinematicResult,
    filt_kin: KinematicResult,
    source_mode: str,
    ema_enabled: bool,
    gripper_open: bool,
    fps: float,
    roi_box: Tuple[int, int, int, int] = ROI_BOX,
    heatmap_overlay: Optional[np.ndarray] = None,
    hand_box: Optional[Tuple[int, int, int, int]] = None,
    hand_label: str = "",
    calib_x: Optional[float] = None,
    status_note: str = "",
    tracking_active: bool = True,
) -> np.ndarray:
    """Kamera görüntüsü üzerine modern, sade ve şık robotik kontrol arayüzü çizer."""
    rx1, ry1, rx2, ry2 = roi_box
    vis = frame.copy()

    # ROI dışını yumuşakça karart
    dim = np.full_like(vis, (10, 13, 18), dtype=np.uint8)
    vis = cv2.addWeighted(vis, 0.68, dim, 0.32, 0)
    roi_patch = frame[ry1:ry2, rx1:rx2]
    if heatmap_overlay is not None:
        hm_u8 = cv2.resize((heatmap_overlay * 255.0).astype(np.uint8), (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_CUBIC)
        hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
        roi_patch = cv2.addWeighted(roi_patch, 0.62, hm_color, 0.38, 0)
    vis[ry1:ry2, rx1:rx2] = roi_patch

    # Modern ince çerçeve + parlak köşe vizör braketleri
    accent_col = (240, 200, 75) if tracking_active else (90, 185, 255)
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (75, 90, 110), 1, cv2.LINE_AA)
    _draw_corner_brackets(vis, rx1, ry1, rx2, ry2, accent_col, length=26, thickness=3)

    # Kalibrasyon merkez çizgisi (varsa)
    if calib_x is not None:
        cx_i = int(round(calib_x))
        for yy in range(ry1 + 14, ry2 - 14, 16):
            cv2.line(vis, (cx_i, yy), (cx_i, min(yy + 8, ry2 - 14)), (130, 175, 220), 1, cv2.LINE_AA)
        _draw_glass_rect(vis, cx_i - 22, ry1 + 6, cx_i + 22, ry1 + 24, alpha=0.65)
        cv2.putText(vis, "0 deg", (cx_i - 16, ry1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 220, 255), 1, cv2.LINE_AA)

    # İskelet Çizgileri: Koyu gölge kontur + canlı iç hat
    p_o = tuple(np.round(pts[0]).astype(int))
    p_d = tuple(np.round(pts[1]).astype(int))
    p_b = tuple(np.round(pts[2]).astype(int))

    cv2.line(vis, p_o, p_d, (15, 18, 24), 8, cv2.LINE_AA)
    cv2.line(vis, p_d, p_b, (15, 18, 24), 8, cv2.LINE_AA)
    cv2.line(vis, p_o, p_d, (60, 175, 255), 4, cv2.LINE_AA)
    cv2.line(vis, p_d, p_b, (110, 240, 160), 4, cv2.LINE_AA)

    joint_spec = [
        (p_o, (55, 155, 255), "Omuz", (14, -14)),
        (p_d, (55, 220, 255), "Dirsek", (-34, 32)),
        (p_b, (115, 245, 145), "Bilek", (14, -14)),
    ]
    for pt, color, label, (ox, oy) in joint_spec:
        cv2.circle(vis, pt, 11, (15, 18, 24), -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 8, color, -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 3, (245, 250, 255), -1, cv2.LINE_AA)
        tx, ty = pt[0] + ox, pt[1] + oy
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        _draw_glass_rect(vis, tx - 7, ty - th - 6, tx + tw + 7, ty + 6, fill=(28, 22, 16), alpha=0.76, border=color)
        cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    # El Kutusu: İnce kenar + köşe braketi + üst rozet
    if hand_box is not None:
        hx1, hy1, hx2, hy2 = hand_box
        hcol = (100, 235, 150) if gripper_open else (70, 145, 255)
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (65, 80, 95), 1, cv2.LINE_AA)
        _draw_corner_brackets(vis, hx1, hy1, hx2, hy2, hcol, length=16, thickness=2)
        if hand_label:
            ly = max(54, hy1 - 10)
            (tw, th), _ = cv2.getTextSize(hand_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            _draw_glass_rect(vis, hx1, ly - th - 8, hx1 + tw + 16, ly + 6, fill=(24, 28, 36), alpha=0.82, border=hcol)
            cv2.putText(vis, hand_label, (hx1 + 8, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hcol, 2, cv2.LINE_AA)

    # Bekleme Modu Kartı (Sade siyah/gri)
    if not tracking_active:
        banner_txt = "ROBOT BEKLEMEDE  |  Baslatmak icin [ENTER] veya [S]"
        (tw, th), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        bw, bh = tw + 44, 38
        bx1 = (FRAME_W - bw) // 2
        by1 = ry1 + 14
        _draw_glass_rect(vis, bx1, by1, bx1 + bw, by1 + bh, fill=(22, 22, 24), alpha=0.86, border=(95, 95, 100))
        cv2.putText(vis, banner_txt, (bx1 + 22, by1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 238), 1, cv2.LINE_AA)

    # Üst Bilgi Bandı (Dümdüz sade siyah/gri)
    _draw_glass_rect(vis, 0, 0, FRAME_W, 38, fill=(20, 20, 22), alpha=0.92)
    cv2.line(vis, (0, 38), (FRAME_W, 38), (62, 62, 66), 1)
    led_col = (210, 210, 215) if tracking_active else (125, 125, 130)
    cv2.circle(vis, (18, 19), 5, led_col, -1, cv2.LINE_AA)
    cv2.putText(vis, source_mode, (32, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 238), 1, cv2.LINE_AA)

    # Sağ üst: FPS ve Filtre kutuları (sade koyu gri)
    fps_txt = f"{fps:2.0f} FPS"
    _draw_glass_rect(vis, FRAME_W - 228, 7, FRAME_W - 148, 31, fill=(34, 34, 38), alpha=0.94, border=(85, 85, 90))
    cv2.putText(vis, fps_txt, (FRAME_W - 216, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (228, 228, 232), 1, cv2.LINE_AA)

    ema_txt = "Filtre: Acik" if ema_enabled else "Filtre: Kapali"
    _draw_glass_rect(vis, FRAME_W - 138, 7, FRAME_W - 12, 31, fill=(34, 34, 38), alpha=0.94, border=(85, 85, 90))
    cv2.putText(vis, ema_txt, (FRAME_W - 126, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (228, 228, 232), 1, cv2.LINE_AA)

    # Kısa durum bildirimi (sade koyu gri)
    if status_note:
        (tw, _), _ = cv2.getTextSize(status_note, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        nx1 = max(14, (FRAME_W - tw - 24) // 2)
        _draw_glass_rect(vis, nx1, FRAME_H - 96, min(FRAME_W - 14, nx1 + tw + 24), FRAME_H - 72, fill=(24, 24, 26), alpha=0.88, border=(90, 90, 95))
        cv2.putText(vis, status_note, (nx1 + 12, FRAME_H - 79), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 235), 1, cv2.LINE_AA)

    # Alt Telemetri Bandı (Dümdüz sade siyah/gri)
    _draw_glass_rect(vis, 0, FRAME_H - 68, FRAME_W, FRAME_H, fill=(20, 20, 22), alpha=0.94)
    cv2.line(vis, (0, FRAME_H - 68), (FRAME_W, FRAME_H - 68), (62, 62, 66), 1)

    grip_txt = "ACIK" if gripper_open else "KAPALI"
    card_fill = (34, 34, 38)
    card_border = (85, 85, 90)
    val_col = (232, 232, 235)
    cards = [
        ("TABAN", f"{filt_kin.base_yaw:+4.0f} deg"),
        ("OMUZ", f"{filt_kin.shoulder_pitch:+4.0f} deg"),
        ("DIRSEK", f"{filt_kin.elbow_pitch:+4.0f} deg"),
        ("BILEK", f"{filt_kin.wrist_pitch:+4.0f} deg"),
        ("KISKAC", grip_txt),
    ]
    card_w = (FRAME_W - 24 - 4 * 10) // 5
    for idx, (k_lbl, v_lbl) in enumerate(cards):
        cx1 = 12 + idx * (card_w + 10)
        cx2 = cx1 + card_w
        cy1, cy2 = FRAME_H - 61, FRAME_H - 30
        _draw_glass_rect(vis, cx1, cy1, cx2, cy2, fill=card_fill, alpha=0.95, border=card_border)
        cv2.putText(vis, k_lbl, (cx1 + 10, cy1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 165, 170), 1, cv2.LINE_AA)
        cv2.putText(vis, v_lbl, (cx1 + 74, cy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, val_col, 1, cv2.LINE_AA)

    shortcut_txt = "[ENTER/S] Baslat  |  [1-5] Kamera  |  [K] Kalibre  |  [Y] Donus  |  [G] El  |  [E] Filtre  |  [SPACE] Kiskac  |  [R] Sifirla  |  [Q] Cikis"
    cv2.putText(vis, shortcut_txt, (16, FRAME_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 175, 180), 1, cv2.LINE_AA)
    return vis


def fit_frame_preserve_aspect(raw_frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Kameradan gelen görüntüyü zumlamadan/kırpmadan tüm görüş açısıyla hedef boyuta sığdırır."""
    sh, sw = raw_frame.shape[:2]
    scale = min(target_w / float(sw), target_h / float(sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = cv2.resize(raw_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), (20, 23, 30), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


class AsyncWebcamStream:
    """
    Kamerayı arka plan thread'inde 640x480 (~30 FPS) okur.
    Iriun vb. sanal kameralarda akış donarsa (2.5 sn yeni kare gelmezse) otomatik yeniden bağlanır.
    """

    def __init__(self, camera_index: int) -> None:
        self.camera_index = camera_index
        self.cap: Optional[cv2.VideoCapture] = None
        self.opened = False
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_ok_t: float = time.perf_counter()
        self._reconnect_requested: bool = False
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._open_capture()
        if self.opened:
            ok, fr = self.cap.read()
            if ok and fr is not None:
                self._frame = fr
                self._frame_id = 1
                self._last_ok_t = time.perf_counter()
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _open_capture(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        self.cap = cap
        self.opened = cap.isOpened()
        if self.opened:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def request_reconnect(self) -> None:
        self._reconnect_requested = True

    def _reader_loop(self) -> None:
        fail_count = 0
        while self._running:
            if self._reconnect_requested:
                self._reconnect_requested = False
                fail_count = 0
                self._open_capture()
                self._last_ok_t = time.perf_counter()
                time.sleep(0.05)
                continue

            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.15)
                self._open_capture()
                continue

            ok, fr = self.cap.read()
            now = time.perf_counter()
            if ok and fr is not None:
                fail_count = 0
                self._last_ok_t = now
                with self._lock:
                    self._frame = fr
                    self._frame_id += 1
                time.sleep(0.002)
            else:
                fail_count += 1
                if fail_count >= 35 or (now - self._last_ok_t) >= 2.5:
                    fail_count = 0
                    self._open_capture()
                    self._last_ok_t = time.perf_counter()
                    time.sleep(0.1)
                else:
                    time.sleep(0.01)

    def read_latest(self) -> Tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._frame is None:
                return None, self._frame_id
            return self._frame.copy(), self._frame_id

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


def make_studio_background() -> np.ndarray:
    """Kamera bağlı değilse kullanılacak ızgaralı stüdyo arka planı."""
    bg = np.full((FRAME_H, FRAME_W, 3), (34, 38, 46), dtype=np.uint8)
    for x in range(0, FRAME_W, 40):
        cv2.line(bg, (x, 0), (x, FRAME_H), (42, 47, 56), 1)
    for y in range(0, FRAME_H, 40):
        cv2.line(bg, (0, y), (FRAME_W, y), (42, 47, 56), 1)
    return bg


def run_headless_check(output_dir: Path, arm_style: str = "humanoid") -> None:
    """Kinematik dönüşümleri, EMA filtre gürültü azaltımını ve yan yana demo görüntüsünü doğrular."""
    from src.simulation.arm_controller import CUSTOM_SCENE_PATH, HUMANOID_SCENE_PATH

    output_dir.mkdir(parents=True, exist_ok=True)
    mapper = ArmKinematicsMapper(ema_decay=0.70)
    scene_p = CUSTOM_SCENE_PATH if arm_style == "classic" else HUMANOID_SCENE_PATH
    ctrl = RobotArmController(mode="SIM", scene_path=scene_p)

    # 1. Temel insan kolu pozlarında kinematik doğruluk testi
    poses = [
        ("Kol Yukari Kalkik", (260, 240), (310, 150), (355, 80)),
        ("Kol Yatay & Duz (0 deg bukuk)", (240, 220), (330, 220), (420, 220)),
        ("Dirsek 90 Derece Bukuk", (250, 220), (340, 220), (340, 130)),
        ("Masaya Dogru Alcalmis Kol", (260, 180), (315, 265), (385, 295)),
    ]
    print("=== KINEMATIK DONUSUM DOGRULAMASI ===")
    for name, po, pd, pb in poses:
        mapper.reset()
        raw_k, _ = mapper.keypoints_to_angles(po, pd, pb, roi_box=ROI_BOX)
        print(
            f"  {name:<30} -> Taban:{raw_k.base_yaw:+6.1f} | Omuz:{raw_k.shoulder_pitch:+6.1f} | Dirsek:{raw_k.elbow_pitch:+6.1f}"
        )

    # 2. Filtre Karşılaştırma Testi (Ham vs EMA vs One-Euro: Sabit titreme + Hızlı hareket takibi)
    rng = np.random.default_rng(42)
    mapper_ema = ArmKinematicsMapper(ema_decay=0.70)
    mapper_oe = ArmKinematicsMapper(ema_decay=0.70)
    raw_s, ema_s, oe_s = [], [], []
    for _ in range(80):
        noisy_po = np.array([260.0, 200.0]) + rng.normal(0.0, 3.0, size=2)
        noisy_pd = np.array([330.0, 250.0]) + rng.normal(0.0, 3.0, size=2)
        noisy_pb = np.array([400.0, 210.0]) + rng.normal(0.0, 3.0, size=2)
        rk_e, fk_e = mapper_ema.keypoints_to_angles(noisy_po, noisy_pd, noisy_pb, roi_box=ROI_BOX)
        _, fk_o = mapper_oe.humanoid_to_angles(noisy_po, noisy_pd, noisy_pb, roi_box=ROI_BOX, dt=1.0 / 30.0)
        raw_s.append(rk_e.elbow_pitch)
        ema_s.append(fk_e.elbow_pitch)
        oe_s.append(fk_o.elbow_pitch)

    raw_std = float(np.std(raw_s[15:]))
    ema_std = float(np.std(ema_s[15:]))
    oe_std = float(np.std(oe_s[15:]))
    ema_red = (1.0 - ema_std / max(raw_std, 1e-6)) * 100.0
    oe_red = (1.0 - oe_std / max(raw_std, 1e-6)) * 100.0
    print("\n=== FILTRE KARSILASTIRMA TESTI (Sabit Kol + 3px CNN Gurultusu) ===")
    print(f"  Ham (Filtresiz) Standart Sapma : {raw_std:.2f} derece")
    print(f"  EMA (0.7 / 0.3) Standart Sapma : {ema_std:.2f} derece (Titreme azalimi: %{ema_red:.1f})")
    print(f"  One-Euro Filter Standart Sapma : {oe_std:.2f} derece (Titreme azalimi: %{oe_red:.1f})")

    # 3. Yan yana (Kamera HUD + 3D MuJoCo Robot Kol) önizleme görseli üret
    bg = make_studio_background()
    pts = np.array([[265.0, 185.0], [330.0, 255.0], [405.0, 225.0]])
    mapper.reset()
    if getattr(ctrl, "is_humanoid", False):
        rk, fk = mapper.humanoid_to_angles(pts[0], pts[1], pts[2], roi_box=ROI_BOX, valid=True)
    else:
        rk, fk = mapper.keypoints_to_angles(pts[0], pts[1], pts[2], roi_box=ROI_BOX)
    ctrl.set_joint_angles_deg(
        fk.base_yaw, fk.shoulder_pitch, fk.elbow_pitch, fk.wrist_pitch, gripper_open=True, shoulder_roll=fk.shoulder_roll
    )
    ctrl.step_physics(substeps=80)

    cam_hud = draw_camera_hud(bg, pts, rk, fk, "FARE ISKELET TESTI", True, True, 60.0)
    renderer = mujoco.Renderer(ctrl.model, height=FRAME_H, width=FRAME_W)
    renderer.update_scene(ctrl.data, camera="demo_cam")
    sim_rgb = renderer.render()
    sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)

    combined = np.hstack([cam_hud, sim_bgr])
    out_path = output_dir / "canli_demo_preview.png"
    cv2.imwrite(str(out_path), combined)

    renderer.close()
    ctrl.close()
    print(f"  Yan yana entegrasyon onizlemesi: {out_path}")


def run_live_demo(
    output_mode: Literal["SIM", "ARDUINO"] = "SIM",
    camera_index: int = 0,
    checkpoint_path: Optional[str] = None,
    arm_style: str = "humanoid",
) -> None:
    """Canlı kamera ekranı ve 3D robot kolu eşzamanlı çalıştırır."""
    from src.simulation.arm_controller import CUSTOM_SCENE_PATH, HUMANOID_SCENE_PATH

    scene_p = CUSTOM_SCENE_PATH if arm_style == "classic" else HUMANOID_SCENE_PATH
    ctrl = RobotArmController(mode=output_mode, scene_path=scene_p)
    mapper = ArmKinematicsMapper(ema_decay=0.70)
    skel = InteractiveSkeletonState()
    rng = np.random.default_rng()

    cam_stream = AsyncWebcamStream(camera_index)
    studio_bg = make_studio_background()
    has_webcam = cam_stream.opened
    last_cam_frame_id = -1
    cached_frame = studio_bg.copy()

    # Eğitilmiş PyTorch CNN modeli varsa otomatik yükle (RTX 4050 GPU)
    root_dir = Path(__file__).resolve().parent
    predictor = None
    default_ckpt = Path(checkpoint_path) if checkpoint_path else (root_dir / "outputs" / "best_heatmap_cnn.pth")
    if not default_ckpt.exists() and (root_dir / "outputs" / "best_baseline_cnn.pth").exists():
        default_ckpt = root_dir / "outputs" / "best_baseline_cnn.pth"

    if default_ckpt.exists():
        from src.models.predictor import ArmPosePredictor

        predictor = ArmPosePredictor(default_ckpt)
        source_mode = "CNN"
        status_note = ""
    else:
        source_mode = "MOUSE"
        status_note = "" if has_webcam else "Webcam bulunamadi, test tuvali acik."

    # Eğitilmiş El (Açık/Yumruk) Kıskaç CNN modeli varsa otomatik yükle
    hand_predictor = None
    hand_cnn_enabled = False
    hand_ckpt = root_dir / "outputs" / "best_hand_cnn.pth"
    if hand_ckpt.exists():
        from src.models.hand_cnn import HandGripperPredictor, extract_hand_roi

        hand_predictor = HandGripperPredictor(hand_ckpt)
        hand_cnn_enabled = True

    cv2.namedWindow(CAM_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(CAM_WIN, skel.on_mouse)

    start_t = time.perf_counter()
    prev_t = start_t
    fps_ema = 30.0
    conf = 0.0
    roi_size = DEFAULT_ROI_SIZE
    roi_box = make_roi_box(roi_size)
    arm_side_mode = "AUTO"  # "AUTO", "R", "L"
    enhance_lighting = False
    show_heatmap = False
    tracking_active = False
    stabilizer = KeypointStabilizer(max_jump_px=130.0, persist_frames=4)
    has_good_pts = False
    last_good_pts = skel.points.copy()
    raw_kin = KinematicResult(
        base_yaw=ctrl.target_angles_deg["base_yaw"],
        shoulder_pitch=ctrl.target_angles_deg["shoulder_pitch"],
        elbow_pitch=ctrl.target_angles_deg["elbow_pitch"],
        wrist_pitch=ctrl.target_angles_deg["wrist_pitch"],
        servo_base_180=90.0,
        interior_elbow=125.0,
        shoulder_elev=0.0,
    )
    active_kin = raw_kin

    print("Uygulama baslatildi (BEKLEMEDE). Algilamayi baslatmak icin [ENTER] veya [S] tusuna basin. Cikis: [Q / ESC]")

    with mujoco.viewer.launch_passive(
        ctrl.model,
        ctrl.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        cam_presets = {}
        if getattr(ctrl, "is_panda", False):
            viewer.cam.lookat[:] = [0.24, 0.02, 0.28]
            viewer.cam.distance = 1.18
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0
        elif getattr(ctrl, "is_humanoid", False):
            # Hazır Kamera Açıları ([1]-[5] tuşlarıyla anında geçiş)
            cam_presets = {
                ord("1"): ("Ust-Arka (TPS)", [0.06, 0.0, 0.68], 1.32, 0.0, -38.0),
                ord("2"): ("Sag Omuz Capraz", [0.05, 0.0, 0.66], 1.28, 42.0, -22.0),
                ord("3"): ("On-Capraz Atolye", [0.02, 0.0, 0.64], 1.30, 140.0, -18.0),
                ord("4"): ("Kus Bakisi (Ustten)", [0.12, 0.04, 0.64], 1.05, 0.0, -76.0),
                ord("5"): ("Yan Profil (Yakin)", [0.10, 0.0, 0.66], 1.18, 90.0, -16.0),
            }
            _, lk, dist, az, el = cam_presets[ord("1")]
            viewer.cam.lookat[:] = lk
            viewer.cam.distance = dist
            viewer.cam.azimuth = az
            viewer.cam.elevation = el
        else:
            cam_presets = {
                ord("1"): ("Arka TPS", [0.22, 0.0, 0.54], 1.12, 0.0, -24.0),
                ord("2"): ("Sag Capraz", [0.22, 0.0, 0.54], 1.15, 45.0, -22.0),
                ord("3"): ("On Capraz", [0.22, 0.0, 0.54], 1.15, 135.0, -22.0),
                ord("4"): ("Ustten", [0.22, 0.0, 0.54], 1.05, 0.0, -75.0),
                ord("5"): ("Yan Profil", [0.22, 0.0, 0.54], 1.12, 90.0, -18.0),
            }
            _, lk, dist, az, el = cam_presets[ord("1")]
            viewer.cam.lookat[:] = lk
            viewer.cam.distance = dist
            viewer.cam.azimuth = az
            viewer.cam.elevation = el

        while viewer.is_running():
            loop_start = time.perf_counter()
            now = loop_start
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            new_cam_frame = False
            if has_webcam:
                raw_cam, cam_id = cam_stream.read_latest()
                if raw_cam is not None:
                    if cam_id != last_cam_frame_id:
                        last_cam_frame_id = cam_id
                        cached_frame = cv2.flip(fit_frame_preserve_aspect(raw_cam, FRAME_W, FRAME_H), 1)
                        new_cam_frame = True
                    frame = cached_frame
                else:
                    frame = studio_bg.copy()
            else:
                frame = studio_bg.copy()

            hand_box_vis = None
            hand_label_vis = ""
            if source_mode == "CNN" and predictor is not None:
                if new_cam_frame or not has_webcam:
                    use_multi = conf < 0.35
                    raw_pts, conf = predictor.predict_on_mirrored_frame(
                        frame,
                        roi_box,
                        arm_side=arm_side_mode,
                        enhance_lighting=enhance_lighting,
                        multi_scale=use_multi,
                    )
                    pts, has_good_pts = stabilizer.update(raw_pts, conf)
                    last_good_pts = pts.copy()
                else:
                    pts = last_good_pts.copy()

                # El (Açık / Yumruk) CNN önizlemesi (beklemede de kutu görünür, sadece aktifken kıskacı sürer)
                if hand_cnn_enabled and hand_predictor is not None and has_good_pts and conf >= 0.18:
                    from src.models.hand_cnn import extract_hand_roi

                    hand_crop, hand_box_vis = extract_hand_roi(frame, pts[1], pts[2], out_size=96)
                    if new_cam_frame or not has_webcam:
                        is_open, open_prob = hand_predictor.predict(hand_crop)
                        if tracking_active:
                            ctrl.gripper_open = is_open
                    hand_label_vis = "El: Acik" if (ctrl.gripper_open if tracking_active else hand_predictor.is_open) else "El: Kapali"

                side_lbl = f"{predictor.last_side}" if arm_side_mode == "AUTO" else arm_side_mode
                prefix = "" if tracking_active else "[BEKLEMEDE] "
                mode_label = f"{prefix}CNN ({side_lbl}) | Guven: {conf:.2f}" if has_good_pts else f"{prefix}Kol Araniyor ({conf:.2f})"
            elif source_mode == "NOISY_TEST":
                pts = generate_auto_noisy_keypoints(now - start_t, rng, add_jitter=True)
                mode_label = "Gurultu Testi" if tracking_active else "[BEKLEMEDE] Gurultu Testi"
            else:
                pts = skel.points.copy()
                mode_label = "Fare Modu" if tracking_active else "[BEKLEMEDE] Fare Modu"

            if tracking_active:
                if getattr(ctrl, "is_humanoid", False):
                    pts_ok = has_good_pts if source_mode == "CNN" else True
                    raw_kin, filt_kin = mapper.humanoid_to_angles(
                        pts[0], pts[1], pts[2], roi_box=roi_box, valid=pts_ok, dt=dt
                    )
                else:
                    raw_kin, filt_kin = mapper.keypoints_to_angles(pts[0], pts[1], pts[2], roi_box=roi_box)
                active_kin = filt_kin if mapper.ema.enabled else raw_kin
                ctrl.set_joint_angles_deg(
                    base_yaw=active_kin.base_yaw,
                    shoulder_pitch=active_kin.shoulder_pitch,
                    elbow_pitch=active_kin.elbow_pitch,
                    wrist_pitch=active_kin.wrist_pitch,
                    gripper_open=ctrl.gripper_open,
                    shoulder_roll=active_kin.shoulder_roll,
                )
            # Gerçek zamanlı fizik adımı (dt'ye uyumlu, kasma/yavaş çekim olmadan 1.0x hız)
            real_substeps = max(4, min(20, int(round(dt / 0.002))))
            ctrl.step_physics(substeps=real_substeps)
            viewer.sync()

            vis = draw_camera_hud(
                frame=frame,
                pts=pts,
                raw_kin=raw_kin,
                filt_kin=active_kin,
                source_mode=mode_label,
                ema_enabled=mapper.ema.enabled,
                gripper_open=ctrl.gripper_open,
                fps=fps_ema,
                roi_box=roi_box,
                heatmap_overlay=(predictor.last_heatmap if (show_heatmap and source_mode == "CNN" and predictor is not None) else None),
                hand_box=hand_box_vis,
                hand_label=hand_label_vis,
                calib_x=mapper.calib_center_x,
                status_note=status_note,
                tracking_active=tracking_active,
            )
            cv2.imshow(CAM_WIN, vis)
            if cv2.getWindowProperty(CAM_WIN, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in cam_presets:
                cname, lk, dist, az, el = cam_presets[key]
                viewer.cam.lookat[:] = lk
                viewer.cam.distance = dist
                viewer.cam.azimuth = az
                viewer.cam.elevation = el
                status_note = f"Kamera [{chr(key)}]: {cname}"
            elif key in (13, 10, ord("s"), ord("S")):
                tracking_active = not tracking_active
                stabilizer.reset()
                has_good_pts = False
                mapper.reset()
                status_note = (
                    "Takip BASLATILDI! Duraklatmak icin [ENTER] veya [S]"
                    if tracking_active
                    else "Takip DURAKLATILDI. Devam etmek icin [ENTER] veya [S]"
                )
            elif key in (ord("e"), ord("E")):
                mapper.ema.enabled = not mapper.ema.enabled
            elif key in (ord("t"), ord("T")):
                source_mode = "NOISY_TEST" if source_mode != "NOISY_TEST" else "MOUSE"
                mapper.reset()
            elif key in (ord("m"), ord("M")):
                source_mode = "MOUSE"
                mapper.reset()
            elif key in (ord("c"), ord("C")):
                if predictor is not None:
                    source_mode = "CNN"
                    mapper.reset()
                else:
                    ckpt = Path(checkpoint_path) if checkpoint_path else Path("outputs/best_heatmap_cnn.pth")
                    if ckpt.exists():
                        from src.models.predictor import ArmPosePredictor

                        predictor = ArmPosePredictor(ckpt)
                        source_mode = "CNN"
                        mapper.reset()
                        status_note = f"CNN Aktif: {ckpt.name} ({predictor.device.type.upper()})"
                    else:
                        status_note = "Bilgi: CNN modeli henuz egitilmedi (train.py tamamlaninca aktif olur)."
            elif key in (ord("k"), ord("K")):
                mapper.calibrate_center(pts[2], shoulder_xy=pts[0], elbow_xy=pts[1])
                status_note = f"Merkez kalibre edildi ({'Omuz X' if mapper.yaw_source == 'SHOULDER' else 'Bilek X'})!"
            elif key in (ord("y"), ord("Y")):
                mapper.yaw_source = "WRIST" if mapper.yaw_source == "SHOULDER" else "SHOULDER"
                mapper.clear_calibration()
                mapper.reset()
                status_note = f"Saga-Sola Donus: {'OMUZ KONUMU' if mapper.yaw_source == 'SHOULDER' else 'BILEK KONUMU'}"
            elif key in (ord("a"), ord("A")):
                arm_side_mode = {"AUTO": "R", "R": "L", "L": "AUTO"}[arm_side_mode]
                stabilizer.reset()
                has_good_pts = False
                mapper.reset()
            elif key in (ord("g"), ord("G")):
                if hand_predictor is not None:
                    hand_cnn_enabled = not hand_cnn_enabled
                    hand_predictor.reset()
                    status_note = f"El Kiskac CNN: {'ACIK' if hand_cnn_enabled else 'KAPALI'}"
                else:
                    status_note = "El CNN henuz egitilmedi -> Once el_verisi_topla.bat ve el_modeli_egit.bat calistirin."
            elif key in (ord("v"), ord("V")):
                show_heatmap = not show_heatmap
            elif key in (ord("h"), ord("H")):
                enhance_lighting = not enhance_lighting
                status_note = f"Isik Dengeleme (CLAHE): {'ACIK' if enhance_lighting else 'KAPALI'}"
            elif key in (ord("f"), ord("F")):
                if has_webcam:
                    cam_stream.request_reconnect()
                    status_note = "Kamera baglantisi yenileniyor..."
            elif key in (ord("+"), ord("="), ord("]")):
                roi_size = min(FRAME_H - 104, roi_size + 24)
                roi_box = make_roi_box(roi_size)
            elif key in (ord("-"), ord("_"), ord("[")):
                roi_size = max(320, roi_size - 24)
                roi_box = make_roi_box(roi_size)
            elif key == ord(" "):
                ctrl.gripper_open = not ctrl.gripper_open
            elif key in (ord("r"), ord("R")):
                ctrl.reset_scene()
                skel.reset()
                stabilizer.reset()
                mapper.reset()

            # 30 FPS sınırı: CPU/GPU şişmesini ve Iriun kamera donmasını önler
            frame_budget = 1.0 / TARGET_FPS
            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_budget:
                time.sleep(frame_budget - elapsed)
                mapper.clear_calibration()

    cam_stream.release()
    cv2.destroyAllWindows()
    ctrl.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Canli Kamera + Kinematik + 3D Robot Kol Demosu")
    parser.add_argument("--mode", choices=["SIM", "ARDUINO"], default="SIM", help="Cikti hedefi (SIM veya ARDUINO)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam indeksi (varsayilan: 0)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Egitilmis PyTorch CNN model dosyasi (.pth)")
    parser.add_argument("--classic", action="store_true", help="Klasik masaustu 4-eksen robot kolu acar")
    parser.add_argument("--headless-check", action="store_true", help="Kinematik ve EMA dogrulama testini calistirir")
    args = parser.parse_args()

    arm_style = "classic" if args.classic else "humanoid"
    if args.headless_check:
        run_headless_check(Path(__file__).resolve().parent / "outputs", arm_style=arm_style)
    else:
        run_live_demo(output_mode=args.mode, camera_index=args.camera, checkpoint_path=args.checkpoint, arm_style=arm_style)


if __name__ == "__main__":
    main()
