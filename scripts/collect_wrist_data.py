r"""
Kameradan Hızlı Bilek Bükülme Verisi Toplama Aracı (Yukarı / Düz / Aşağı)
-------------------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe scripts/collect_wrist_data.py

Nasıl Kullanılır:
  1. Kamerada kolunuzu sarı karenin içine alın; model bileğinizi ön kol eksenine
     göre otomatik hizalayıp sağ üstte önizlemesini gösterecektir.
  2. [1] tuşuna basın -> "YUKARI" (bilek yukarı bükülü) kaydı (~300-400 kare).
  3. [2] tuşuna basın -> "DUZ" (bilek ön kolla düz) kaydı (~300-400 kare).
  4. [3] tuşuna basın -> "ASAGI" (bilek aşağı bükülü) kaydı (~300-400 kare).
  5. [0] veya [SPACE] -> Kaydı duraklatır | [Q] veya [ESC] -> Çıkış.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from canli_demo import (
    FRAME_H,
    FRAME_W,
    AsyncWebcamStream,
    DEFAULT_ROI_SIZE,
    fit_frame_preserve_aspect,
    make_roi_box,
    smooth_keypoints_2d,
)
from src.models.predictor import ArmPosePredictor
from src.models.wrist_cnn import extract_wrist_roi


WIN_NAME = "Bilek Verisi Toplama (1: Yukari | 2: Duz | 3: Asagi | 0: Duraklat | Q: Cikis)"


def main() -> None:
    ckpt_path = ROOT_DIR / "outputs" / "best_heatmap_cnn.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Oncelikle kol modeli bulunmalidir: {ckpt_path}")

    dirs = {
        "up": ROOT_DIR / "data" / "processed" / "wrist" / "up",
        "straight": ROOT_DIR / "data" / "processed" / "wrist" / "straight",
        "down": ROOT_DIR / "data" / "processed" / "wrist" / "down",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    counts = {k: len(list(d.glob("*.jpg"))) for k, d in dirs.items()}

    predictor = ArmPosePredictor(ckpt_path)
    cam = AsyncWebcamStream(0)
    if not cam.opened:
        raise RuntimeError("Webcam acilamadi!")

    roi_box = make_roi_box(DEFAULT_ROI_SIZE)
    rx1, ry1, rx2, ry2 = roi_box

    rec_state = "IDLE"  # "IDLE", "up", "straight", "down"
    arm_side_mode = "AUTO"
    has_pts = False
    pts = np.zeros((3, 2), dtype=np.float64)
    last_id = -1
    last_save_t = 0.0

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    print("\n[BILEK VERI TOPLAMA]")
    print("  [1]: YUKARI bukulu bilek | [2]: DUZ bilek | [3]: ASAGI bukulu bilek")
    print("  [0] veya [SPACE]: Duraklat | [A]: Sag/Sol | [Q/ESC]: Cikis\n")

    while True:
        raw, fid = cam.read_latest()
        if raw is None:
            time.sleep(0.01)
            continue

        frame = cv2.flip(fit_frame_preserve_aspect(raw, FRAME_W, FRAME_H), 1)
        new_frame = fid != last_id
        conf = 0.0

        if new_frame:
            last_id = fid
            raw_pts, conf = predictor.predict_on_mirrored_frame(
                frame,
                roi_box,
                arm_side=arm_side_mode,
                enhance_lighting=False,
                multi_scale=False,
            )
            if conf >= 0.14:
                pts = smooth_keypoints_2d(pts, raw_pts, conf, has_pts)
                has_pts = True

        vis = frame.copy()
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 195, 60), 2)

        wrist_crop = None
        if has_pts:
            p_o = tuple(np.round(pts[0]).astype(int))
            p_d = tuple(np.round(pts[1]).astype(int))
            p_b = tuple(np.round(pts[2]).astype(int))
            cv2.line(vis, p_o, p_d, (45, 165, 255), 4, cv2.LINE_AA)
            cv2.line(vis, p_d, p_b, (95, 235, 145), 4, cv2.LINE_AA)
            for pt in (p_o, p_d, p_b):
                cv2.circle(vis, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)

            wrist_crop, (wx1, wy1, wx2, wy2) = extract_wrist_roi(frame, pts[1], pts[2], out_size=96)
            box_col = {
                "up": (80, 235, 130),
                "straight": (255, 200, 70),
                "down": (60, 125, 255),
                "IDLE": (210, 210, 210),
            }[rec_state]
            cv2.rectangle(vis, (wx1, wy1), (wx2, wy2), box_col, 2)

            # Sağ üstte hizalanmış 96x96 bilek önizlemesi (160x160 büyütülmüş)
            preview = cv2.resize(wrist_crop, (160, 160), interpolation=cv2.INTER_NEAREST)
            vis[44:204, FRAME_W - 174 : FRAME_W - 14] = preview
            cv2.rectangle(vis, (FRAME_W - 174, 44), (FRAME_W - 14, 204), box_col, 2)
            cv2.putText(vis, "Hizali Bilek (96x96)", (FRAME_W - 174, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.44, box_col, 1, cv2.LINE_AA)

            now = time.perf_counter()
            if rec_state != "IDLE" and conf >= 0.14 and (now - last_save_t) >= 0.055:
                last_save_t = now
                counts[rec_state] += 1
                fname = dirs[rec_state] / f"{rec_state}_{counts[rec_state]:05d}.jpg"
                cv2.imwrite(str(fname), wrist_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # Üst ve alt bilgi bantları
        cv2.rectangle(vis, (0, 0), (FRAME_W, 38), (22, 26, 34), -1)
        state_txt = {
            "IDLE": "DURAKLATILDI",
            "up": "KAYIT: YUKARI",
            "straight": "KAYIT: DUZ",
            "down": "KAYIT: ASAGI",
        }[rec_state]
        cv2.putText(
            vis,
            f"{state_txt}  |  Yukari:{counts['up']}  Duz:{counts['straight']}  Asagi:{counts['down']}  |  Yon:{arm_side_mode}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 245, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(vis, (0, FRAME_H - 42), (FRAME_W, FRAME_H), (20, 23, 30), -1)
        cv2.putText(
            vis,
            "[1] YUKARI | [2] DUZ | [3] ASAGI | [0 / SPACE] Duraklat | [A] Sag/Sol | [Q / ESC] Cikis",
            (12, FRAME_H - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (185, 215, 245),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WIN_NAME, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord("1"):
            rec_state = "up"
        elif key == ord("2"):
            rec_state = "straight"
        elif key == ord("3"):
            rec_state = "down"
        elif key in (ord("0"), ord(" ")):
            rec_state = "IDLE"
        elif key in (ord("a"), ord("A")):
            arm_side_mode = {"AUTO": "R", "R": "L", "L": "AUTO"}[arm_side_mode]

    cam.release()
    cv2.destroyAllWindows()
    print(f"[TAMAMLANDI] Toplam kare -> Yukari: {counts['up']} | Duz: {counts['straight']} | Asagi: {counts['down']}")


if __name__ == "__main__":
    main()
