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


CAM_WIN = "Canli Kamera + Kol Iskeleti -> 3D Robot Kol"
FRAME_W, FRAME_H = 960, 780
DEFAULT_ROI_SIZE = 672


def make_roi_box(roi_size: int) -> Tuple[int, int, int, int]:
    """Kare ROI çerçevesini üst ve alt bilgi bantları arasına ortalar."""
    max_fit = FRAME_H - 34 - 66 - 10
    size = int(np.clip(roi_size, 320, max_fit))
    x1 = (FRAME_W - size) // 2
    y1 = 34 + ((FRAME_H - 34 - 66 - size) // 2) + 2
    return (x1, y1, x1 + size, y1 + size)


ROI_BOX = make_roi_box(DEFAULT_ROI_SIZE)
ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = ROI_BOX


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


def smooth_keypoints_2d(
    prev_pts: np.ndarray,
    new_pts: np.ndarray,
    conf: float,
    has_prev: bool,
) -> np.ndarray:
    """
    2D eklem koordinatlarını güven skoruna bağlı EMA ile yumuşatır ve
    tek karelik arka plan sıçramalarını (outlier) bastırır.
    """
    if not has_prev:
        return new_pts.copy()

    # Güven yüksekse hızlı takip (alpha=0.55), düşükse daha temkinli (alpha=0.22)
    alpha = float(np.clip(0.18 + 0.55 * conf, 0.20, 0.65))
    out = prev_pts.copy()
    for i in range(3):
        jump = float(np.linalg.norm(new_pts[i] - prev_pts[i]))
        # Düşük güvende tek karede 110 px'ten büyük ani sıçramayı kısıtla
        eff_alpha = alpha * 0.35 if (jump > 110.0 and conf < 0.45) else alpha
        out[i] = (1.0 - eff_alpha) * prev_pts[i] + eff_alpha * new_pts[i]
    return out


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
    status_note: str = "",
) -> np.ndarray:
    """Kamera görüntüsü üzerine ROI kutusu, Omuz-Dirsek-Bilek iskeleti ve açı/FPS bilgilerini çizer."""
    rx1, ry1, rx2, ry2 = roi_box
    vis = frame.copy()

    # ROI dışını hafifçe karart ki tam kadraj da rahatça görünsün
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (FRAME_W, FRAME_H), (12, 14, 18), -1)
    vis = cv2.addWeighted(vis, 0.76, overlay, 0.24, 0)
    roi_patch = frame[ry1:ry2, rx1:rx2]
    if heatmap_overlay is not None:
        hm_u8 = cv2.resize((heatmap_overlay * 255.0).astype(np.uint8), (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_CUBIC)
        hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        roi_patch = cv2.addWeighted(roi_patch, 0.58, hm_color, 0.42, 0)
    vis[ry1:ry2, rx1:rx2] = roi_patch

    # ROI Çerçevesi
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 195, 60), 2)
    cv2.putText(
        vis,
        f"CNN Ust Vucut ROI ({rx2 - rx1}x{ry2 - ry1} -> 256x256)",
        (rx1 + 6, ry1 - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 215, 110),
        1,
        cv2.LINE_AA,
    )

    # İskelet Çizgileri (Omuz -> Dirsek -> Bilek)
    p_o = tuple(np.round(pts[0]).astype(int))
    p_d = tuple(np.round(pts[1]).astype(int))
    p_b = tuple(np.round(pts[2]).astype(int))

    cv2.line(vis, p_o, p_d, (45, 165, 255), 5, cv2.LINE_AA)
    cv2.line(vis, p_d, p_b, (95, 235, 145), 5, cv2.LINE_AA)

    joint_Spec = [
        (p_o, (30, 120, 255), "Omuz", (12, -10)),
        (p_d, (35, 215, 255), "Dirsek", (-22, 24)),
        (p_b, (75, 240, 110), "Bilek", (12, -10)),
    ]
    for pt, color, label, (ox, oy) in joint_Spec:
        cv2.circle(vis, pt, 10, (20, 20, 25), -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 7, color, -1, cv2.LINE_AA)
        cv2.putText(vis, label, (pt[0] + ox, pt[1] + oy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2, cv2.LINE_AA)

    if hand_box is not None:
        hx1, hy1, hx2, hy2 = hand_box
        hcol = (80, 235, 130) if gripper_open else (50, 125, 255)
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), hcol, 2)
        if hand_label:
            cv2.putText(vis, hand_label, (hx1, max(48, hy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hcol, 2, cv2.LINE_AA)

    # Üst Bilgi Şeridi
    cv2.rectangle(vis, (0, 0), (FRAME_W, 34), (22, 26, 34), -1)
    ema_txt = "ACIK (0.7/0.3)" if ema_enabled else "KAPALI (HAM)"
    ema_col = (90, 235, 140) if ema_enabled else (90, 110, 255)
    cv2.putText(vis, f"KAYNAK: {source_mode}  |  FPS: {fps:4.1f}", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"EMA: {ema_txt}", (FRAME_W - 195, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ema_col, 2, cv2.LINE_AA)

    # Alt Kinematik Gösterge Bandı
    cv2.rectangle(vis, (0, FRAME_H - 66), (FRAME_W, FRAME_H), (20, 23, 30), -1)
    grip_txt = "ACIK" if gripper_open else "KAPALI"
    cv2.putText(
        vis,
        f"Aci (Derece) -> Taban: {filt_kin.base_yaw:+5.1f}  |  Omuz: {filt_kin.shoulder_pitch:+5.1f}  |  Dirsek: {filt_kin.elbow_pitch:+5.1f}  |  Kiskac: {grip_txt}",
        (12, FRAME_H - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (140, 225, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "[C] CNN | [A] Sag/Sol | [G] El Kiskac | [V] Isi Haritasi | [H] Isik | [E] EMA | [+/-] Kare | [SPACE] Kiskac | [R] Sifirla",
        (12, FRAME_H - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (195, 202, 215),
        1,
        cv2.LINE_AA,
    )

    if status_note:
        cv2.putText(vis, status_note, (12, FRAME_H - 74), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 205, 255), 1, cv2.LINE_AA)

    return vis


def fit_frame_preserve_aspect(raw_frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Kameradan gelen görüntüyü en-boy oranını bozmadan (kol açılarını eğmeden) hedef boyuta sığdırır."""
    sh, sw = raw_frame.shape[:2]
    scale = max(target_w / float(sw), target_h / float(sh))
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = cv2.resize(raw_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


class AsyncWebcamStream:
    """
    Kamerayı arka plan thread'inde 640x480 (~30 FPS) okur.
    Ana döngü (CNN + 3D MuJoCo) kamera beklerken asla bloklanmaz/kasmaz.
    """

    def __init__(self, camera_index: int) -> None:
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_index)

        self.opened = self.cap.isOpened()
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if self.opened:
            # 640x480 donanım olarak 29-30 FPS verir (1280x720 bu kamerada 10 FPS'e düşüyor)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, fr = self.cap.read()
            if ok:
                self._frame = fr
                self._frame_id = 1
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, fr = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = fr
                    self._frame_id += 1
            else:
                time.sleep(0.005)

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


def run_headless_check(output_dir: Path) -> None:
    """Kinematik dönüşümleri, EMA filtre gürültü azaltımını ve yan yana demo görüntüsünü doğrular."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mapper = ArmKinematicsMapper(ema_decay=0.70)
    ctrl = RobotArmController(mode="SIM")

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

    # 2. EMA Titreme Azaltma Testi (Sabit kol + rastgele CNN piksel gürültüsü)
    rng = np.random.default_rng(42)
    mapper.reset()
    mapper.ema.enabled = True
    raw_elbows, filt_elbows = [], []
    for _ in range(80):
        noisy_po = np.array([260.0, 200.0]) + rng.normal(0.0, 3.0, size=2)
        noisy_pd = np.array([330.0, 250.0]) + rng.normal(0.0, 3.0, size=2)
        noisy_pb = np.array([400.0, 210.0]) + rng.normal(0.0, 3.0, size=2)
        rk, fk = mapper.keypoints_to_angles(noisy_po, noisy_pd, noisy_pb, roi_box=ROI_BOX)
        raw_elbows.append(rk.elbow_pitch)
        filt_elbows.append(fk.elbow_pitch)

    raw_std = float(np.std(raw_elbows[15:]))
    filt_std = float(np.std(filt_elbows[15:]))
    reduction_pct = (1.0 - filt_std / max(raw_std, 1e-6)) * 100.0
    print(f"\n=== EMA FILTRE TITREME TESTI (0.7*eski + 0.3*tahmin) ===")
    print(f"  Ham Aci Standart Sapmasi      : {raw_std:.2f} derece")
    print(f"  EMA Filtreli Standart Sapma   : {filt_std:.2f} derece (Titreme azalimi: %{reduction_pct:.1f})")

    # 3. Yan yana (Kamera HUD + 3D MuJoCo Robot Kol) önizleme görseli üret
    bg = make_studio_background()
    pts = np.array([[265.0, 185.0], [330.0, 255.0], [405.0, 225.0]])
    rk, fk = mapper.keypoints_to_angles(pts[0], pts[1], pts[2], roi_box=ROI_BOX)
    ctrl.set_joint_angles_deg(fk.base_yaw, fk.shoulder_pitch, fk.elbow_pitch, gripper_open=True)
    ctrl.step_physics(substeps=60)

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
) -> None:
    """Canlı kamera ekranı ve 3D robot kolu eşzamanlı çalıştırır."""
    ctrl = RobotArmController(mode=output_mode)
    mapper = ArmKinematicsMapper(ema_decay=0.70)
    skel = InteractiveSkeletonState()
    rng = np.random.default_rng()

    cam_stream = AsyncWebcamStream(camera_index)
    studio_bg = make_studio_background()
    has_webcam = cam_stream.opened
    last_cam_frame_id = -1
    cached_frame = studio_bg.copy()

    # Eğitilmiş PyTorch CNN modeli varsa otomatik yükle (RTX 4050 GPU)
    predictor = None
    default_ckpt = Path(checkpoint_path) if checkpoint_path else Path("outputs/best_heatmap_cnn.pth")
    if not default_ckpt.exists() and Path("outputs/best_baseline_cnn.pth").exists():
        default_ckpt = Path("outputs/best_baseline_cnn.pth")

    if default_ckpt.exists():
        from src.models.predictor import ArmPosePredictor

        predictor = ArmPosePredictor(default_ckpt)
        source_mode = "CNN"
        status_note = f"CNN Aktif: {default_ckpt.name} ({predictor.device.type.upper()})"
    else:
        source_mode = "MOUSE"
        status_note = "" if has_webcam else "Not: Webcam bulunamadi, studyo tuvali uzerinde calisiliyor."

    # Eğitilmiş El (Açık/Yumruk) Kıskaç CNN modeli varsa otomatik yükle
    hand_predictor = None
    hand_cnn_enabled = False
    hand_ckpt = Path("outputs/best_hand_cnn.pth")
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
    has_good_pts = False
    last_good_pts = skel.points.copy()

    print("\n[BILGI] Canli Kamera -> Kinematik -> 3D Robot Kol demosu baslatildi!")
    print("  -> Sol pencerede SOL TIK ile Omuz/Dirsek/Bilek noktalarini surukleyin")
    print("     veya SAG TIK basili tutarak sadece bilegi gezdirin.")
    print("  -> [T]: Gurultulu otomatik iskelet testi | [E]: EMA Titreme Filtresi Ac/Kapat")
    print("  -> [SPACE]: Kiskac Ac/Kapat | [R]: Sahneyi Sifirla | [Q / ESC]: Cikis\n")

    with mujoco.viewer.launch_passive(
        ctrl.model,
        ctrl.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        if getattr(ctrl, "is_panda", False):
            viewer.cam.lookat[:] = [0.24, 0.02, 0.28]
            viewer.cam.distance = 1.18
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0
        else:
            viewer.cam.lookat[:] = [0.20, 0.0, 0.49]
            viewer.cam.distance = 0.88
            viewer.cam.azimuth = 138.0
            viewer.cam.elevation = -22.0

        while viewer.is_running():
            now = time.perf_counter()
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
                    if conf >= 0.14:
                        last_good_pts = smooth_keypoints_2d(last_good_pts, raw_pts, conf, has_good_pts)
                        has_good_pts = True
                        pts = last_good_pts.copy()
                    else:
                        pts = last_good_pts.copy()
                else:
                    pts = last_good_pts.copy()

                # El (Açık / Yumruk) CNN ile kıskaç kontrolü
                if hand_cnn_enabled and hand_predictor is not None and has_good_pts and conf >= 0.14:
                    from src.models.hand_cnn import extract_hand_roi

                    hand_crop, hand_box_vis = extract_hand_roi(frame, pts[1], pts[2], out_size=96)
                    if new_cam_frame or not has_webcam:
                        is_open, open_prob = hand_predictor.predict(hand_crop)
                        ctrl.gripper_open = is_open
                    hand_label_vis = f"El: {'ACIK' if ctrl.gripper_open else 'YUMRUK'}"

                side_lbl = f"{predictor.last_side}({arm_side_mode})"
                mode_label = f"CANLI CNN {side_lbl} | Guven:{conf:.2f}" if conf >= 0.14 else f"KOL ARANIYOR ({arm_side_mode}) | Guven:{conf:.2f}"
            elif source_mode == "NOISY_TEST":
                pts = generate_auto_noisy_keypoints(now - start_t, rng, add_jitter=True)
                mode_label = "OTOMATIK GURULTU TESTI"
            else:
                pts = skel.points.copy()
                mode_label = "FARE ISKELET KONTROLU"

            raw_kin, filt_kin = mapper.keypoints_to_angles(pts[0], pts[1], pts[2], roi_box=roi_box)
            active_kin = filt_kin if mapper.ema.enabled else raw_kin

            ctrl.set_joint_angles_deg(
                base_yaw=active_kin.base_yaw,
                shoulder_pitch=active_kin.shoulder_pitch,
                elbow_pitch=active_kin.elbow_pitch,
                gripper_open=ctrl.gripper_open,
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
                status_note=status_note,
            )
            cv2.imshow(CAM_WIN, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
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
            elif key in (ord("a"), ord("A")):
                arm_side_mode = {"AUTO": "R", "R": "L", "L": "AUTO"}[arm_side_mode]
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
            elif key in (ord("+"), ord("="), ord("]")):
                roi_size = min(670, roi_size + 24)
                roi_box = make_roi_box(roi_size)
            elif key in (ord("-"), ord("_"), ord("[")):
                roi_size = max(320, roi_size - 24)
                roi_box = make_roi_box(roi_size)
            elif key == ord(" "):
                ctrl.gripper_open = not ctrl.gripper_open
            elif key in (ord("r"), ord("R")):
                ctrl.reset_scene()
                skel.reset()
                mapper.reset()

    cam_stream.release()
    cv2.destroyAllWindows()
    ctrl.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Canli Kamera + Kinematik + 3D Robot Kol Demosu")
    parser.add_argument("--mode", choices=["SIM", "ARDUINO"], default="SIM", help="Cikti hedefi (SIM veya ARDUINO)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam indeksi (varsayilan: 0)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Egitilmis PyTorch CNN model dosyasi (.pth)")
    parser.add_argument("--headless-check", action="store_true", help="Kinematik ve EMA dogrulama testini calistirir")
    args = parser.parse_args()

    if args.headless_check:
        run_headless_check(Path(__file__).resolve().parent / "outputs")
    else:
        run_live_demo(output_mode=args.mode, camera_index=args.camera, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
