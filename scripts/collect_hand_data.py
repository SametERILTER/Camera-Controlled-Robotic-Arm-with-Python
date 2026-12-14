r"""
Kameradan Hızlı El Verisi Toplama Aracı (Açık El vs. Yumruk)
------------------------------------------------------------
Çalıştırma:
    .\.venv\Scripts\python.exe scripts/collect_hand_data.py

Nasıl Kullanılır:
  1. Kamerada kolunuzu mavi karenin içine alın; model bileğinizin ucundaki
     YEŞİL/TURUNCU el kutusunu otomatik takip edecektir.
  2. [1] tuşuna basın -> "ACIK EL" kaydı başlar (~400-600 kare boyunca kolunuzu gezdirin).
  3. [2] tuşuna basın -> "YUMRUK (KAPALI)" kaydı başlar (~400-600 kare boyunca gezdirin).
  4. [0] veya [SPACE] -> Kaydı duraklatır | [Q] veya [ESC] -> Çıkış.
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
    KeypointStabilizer,
    fit_frame_preserve_aspect,
    make_roi_box,
)
from src.models.hand_cnn import extract_hand_roi
from src.models.predictor import ArmPosePredictor


WIN_NAME = "El Verisi Toplama Araci (1: Acik El | 2: Yumruk | 0: Duraklat | Q: Cikis)"


def main() -> None:
    ckpt_path = ROOT_DIR / "outputs" / "best_heatmap_cnn.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Oncelikle kol modeli egitilmis olmalidir: {ckpt_path}")

    out_open = ROOT_DIR / "data" / "processed" / "hand" / "open"
    out_closed = ROOT_DIR / "data" / "processed" / "hand" / "closed"
    out_open.mkdir(parents=True, exist_ok=True)
    out_closed.mkdir(parents=True, exist_ok=True)

    count_open = len(list(out_open.glob("*.jpg")))
    count_closed = len(list(out_closed.glob("*.jpg")))

    predictor = ArmPosePredictor(ckpt_path)
    cam = AsyncWebcamStream(0)
    if not cam.opened:
        raise RuntimeError("Webcam acilamadi!")

    roi_box = make_roi_box(DEFAULT_ROI_SIZE)
    rx1, ry1, rx2, ry2 = roi_box

    rec_state = "IDLE"  # "IDLE", "open", "closed"
    arm_side_mode = "AUTO"
    last_cam_id = -1
    last_save_t = 0.0
    save_interval = 0.08  # ~12 kare/sn (birbirinin aynısı kareleri önler)

    stabilizer = KeypointStabilizer(max_jump_px=130.0, persist_frames=4)
    has_good = False
    last_pts = np.array([[480.0, 220.0], [520.0, 320.0], [580.0, 280.0]], dtype=np.float64)
    conf = 0.0
    cached_frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    print("\n[BILGI] El verisi toplama araci hazir!")
    print("  [1]: Acik El kaydini baslat/durdur")
    print("  [2]: Yumruk (Kapali El) kaydini baslat/durdur")
    print("  [0 / SPACE]: Duraklat  |  [A]: Sag/Sol Oto  |  [Q / ESC]: Cikis\n")

    while True:
        raw_cam, cam_id = cam.read_latest()
        new_frame = False
        if raw_cam is not None and cam_id != last_cam_id:
            last_cam_id = cam_id
            cached_frame = cv2.flip(fit_frame_preserve_aspect(raw_cam, FRAME_W, FRAME_H), 1)
            new_frame = True

        frame = cached_frame
        if new_frame:
            raw_pts, conf = predictor.predict_on_mirrored_frame(frame, roi_box, arm_side=arm_side_mode, multi_scale=True)
            last_pts, has_good = stabilizer.update(raw_pts, conf)

        hand_crop, (hx1, hy1, hx2, hy2) = extract_hand_roi(frame, last_pts[1], last_pts[2], out_size=96)

        now = time.perf_counter()
        if rec_state in ("open", "closed") and has_good and conf >= 0.14 and (now - last_save_t) >= save_interval:
            last_save_t = now
            ts_ms = int(time.time() * 1000)
            if rec_state == "open":
                count_open += 1
                cv2.imwrite(str(out_open / f"open_{ts_ms}_{count_open:05d}.jpg"), hand_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            else:
                count_closed += 1
                cv2.imwrite(str(out_closed / f"closed_{ts_ms}_{count_closed:05d}.jpg"), hand_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # Görselleştirme
        vis = frame.copy()
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (255, 195, 60), 2)

        p_o, p_d, p_b = [tuple(np.round(p).astype(int)) for p in last_pts]
        cv2.line(vis, p_o, p_d, (45, 165, 255), 4, cv2.LINE_AA)
        cv2.line(vis, p_d, p_b, (95, 235, 145), 4, cv2.LINE_AA)
        for p in (p_o, p_d, p_b):
            cv2.circle(vis, p, 6, (255, 255, 255), -1, cv2.LINE_AA)

        box_col = (50, 230, 100) if rec_state == "open" else ((40, 120, 255) if rec_state == "closed" else (210, 210, 210))
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), box_col, 3)
        cv2.putText(vis, "EL ROI", (hx1, max(20, hy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 2, cv2.LINE_AA)

        # Sağ üst köşeye 96x96 el kırpımının 144x144 önizlemesini koy
        preview = cv2.resize(hand_crop, (144, 144), interpolation=cv2.INTER_NEAREST)
        vis[46 : 46 + 144, FRAME_W - 156 : FRAME_W - 12] = preview
        cv2.rectangle(vis, (FRAME_W - 156, 46), (FRAME_W - 12, 190), box_col, 2)

        # Üst Bilgi Bandı
        cv2.rectangle(vis, (0, 0), (FRAME_W, 40), (20, 24, 32), -1)
        state_txt = {
            "IDLE": "DURAKLATILDI (Baslamak icin [1] veya [2] basin)",
            "open": "KAYIT ACIK: ACIK EL (Parmaklari acip kolu gezdirin)",
            "closed": "KAYIT ACIK: YUMRUK / KAPALI EL (Kolu gezdirin)",
        }[rec_state]
        cv2.putText(vis, state_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, box_col, 2, cv2.LINE_AA)

        # Alt Sayaç Bandı
        cv2.rectangle(vis, (0, FRAME_H - 64), (FRAME_W, FRAME_H), (20, 24, 32), -1)
        cv2.putText(
            vis,
            f"Kaydedilen -> Acik El: {count_open} kare   |   Yumruk (Kapali): {count_closed} kare   |   Guven: {conf:.2f}",
            (14, FRAME_H - 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (140, 225, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            "[1] Acik El Kayit | [2] Yumruk Kayit | [0/SPACE] Duraklat | [A] Sag/Sol Oto | [Q/ESC] Bitir ve Cik",
            (14, FRAME_H - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 205, 215),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WIN_NAME, vis)
        if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord("1"):
            rec_state = "open" if rec_state != "open" else "IDLE"
        elif key == ord("2"):
            rec_state = "closed" if rec_state != "closed" else "IDLE"
        elif key in (ord("0"), ord(" ")):
            rec_state = "IDLE"
        elif key in (ord("a"), ord("A")):
            arm_side_mode = {"AUTO": "R", "R": "L", "L": "AUTO"}[arm_side_mode]

    cam.release()
    cv2.destroyAllWindows()
    print(f"\n[TAMAM] Toplam Acik El: {count_open} | Toplam Yumruk: {count_closed}")
    print("Siradaki adim: el_modeli_egit.bat dosyasini calistirarak El CNN modelini 1 dakikada egitin.")


if __name__ == "__main__":
    main()
