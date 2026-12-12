r"""
MPII Human Pose Veri Seti Akıllı Ön İşleme ve Üst Vücut Kırpma Kodu (preprocess_mpii.py)
---------------------------------------------------------------------------------------
Özellikler:
  1. Disk Tasarruflu Akış (Streaming): 11.3 GB'lık mpii_human_pose_v1.tar.gz arşivini diske
     çıkartmadan (25.000 ham dosya oluşturmadan) doğrudan RAM üzerinde sıralı okur.
  2. Hedef Eklem ve Görünürlük Filtresi: Sadece kol eklemleri (Omuz, Dirsek, Bilek) tamamen
     görünür (is_visible == 1) ve yeterli çözünürlükte olan kişileri seçer.
  3. Anatomik Tutarlılık: Sağ Kol (12, 11, 10) örneklerini doğrudan; Sol Kol (13, 14, 15)
     örneklerini ise yatay aynalayarak (anatomik Sağ Kol formatında) 1:1 kare 256x256 kırpar.
  4. Sızıntısız (Leak-Free) Ayrım: Aynı YouTube videosundan (vidx) gelen kareler aynı grupta
     tutularak %80 Train / %10 Val / %10 Test ayrımı yapılır.
  5. Sunum Görseli: outputs/preprocessing_showcase.png (Ham Fotoğraf vs 256x256 Kırpım) üretir.

Çalıştırma:
    .\.venv\Scripts\python.exe scripts/preprocess_mpii.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import scipy.io as sio
from tqdm import tqdm


# MPII 0-indeksli eklem kimlikleri
RIGHT_ARM_IDS = (12, 11, 10)  # Sağ Omuz, Sağ Dirsek, Sağ Bilek
LEFT_ARM_IDS = (13, 14, 15)   # Sol Omuz, Sol Dirsek, Sol Bilek
UPPER_CONTEXT_IDS = (7, 8, 9, 12, 13)  # Thorax, Upper Neck, Head Top, Omuzlar


def _to_list(obj: Any) -> List[Any]:
    """MATLAB struct alanı tek elemanlı veya dizi olduğunda güvenli Python listesine çevirir."""
    if obj is None:
        return []
    if isinstance(obj, np.ndarray):
        if obj.size == 0:
            return []
        if obj.ndim == 0:
            return [obj.item()]
        return list(obj.flat)
    return [obj]


def _parse_visibility(vis_val: Any) -> int:
    """MPII is_visible alanını (1, 0, '1', '0', boş dizi) güvenli tam sayıya çevirir."""
    if vis_val is None:
        return 0
    if isinstance(vis_val, np.ndarray):
        if vis_val.size == 0:
            return 0
        vis_val = vis_val.item()
    if isinstance(vis_val, (bytes, str)):
        s = vis_val.decode("utf-8") if isinstance(vis_val, bytes) else vis_val
        s = s.strip()
        return 1 if s == "1" else 0
    try:
        return 1 if int(vis_val) == 1 else 0
    except (ValueError, TypeError):
        return 0


def extract_person_candidates_from_mat(mat_path: Path) -> Tuple[Dict[str, List[Dict]], Dict[str, int]]:
    """
    MPII .mat etiket dosyasını okur ve görüntü adına göre kırpılacak geçerli kişi adaylarını çıkarır.
    """
    print(f"[1/3] MPII etiket dosyasi okunuyor: {mat_path}")
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    release = mat["RELEASE"]

    annolist = _to_list(release.annolist)
    img_train = np.asarray(release.img_train).flatten()

    # İstatistik sayaçları (Sunum Slayt 1-2 için raporlanacak)
    stats = {
        "total_images_in_mat": len(annolist),
        "train_annotated_images": 0,
        "total_person_rects": 0,
        "filtered_invisible_or_missing": 0,
        "valid_arm_candidates": 0,
    }

    by_image: Dict[str, List[Dict]] = defaultdict(list)

    for img_idx, ann in enumerate(annolist):
        if img_idx >= len(img_train) or int(img_train[img_idx]) != 1:
            continue
        stats["train_annotated_images"] += 1

        if not hasattr(ann, "image") or not hasattr(ann.image, "name"):
            continue
        img_name = str(ann.image.name).strip()

        # Video grup kimliği (aynı videodan gelen karelerin hem train hem test'e düşmesini engeller)
        vidx = getattr(ann, "vidx", None)
        if isinstance(vidx, np.ndarray):
            vidx = int(vidx.item()) if vidx.size == 1 else None
        group_key = f"vid_{int(vidx)}" if isinstance(vidx, (int, np.integer)) else f"img_{img_name}"

        rects = _to_list(getattr(ann, "annorect", None))
        for r_idx, rect in enumerate(rects):
            stats["total_person_rects"] += 1
            annopoints = getattr(rect, "annopoints", None)
            if annopoints is None or not hasattr(annopoints, "point"):
                stats["filtered_invisible_or_missing"] += 1
                continue

            points = _to_list(annopoints.point)
            joint_map: Dict[int, Tuple[float, float, int]] = {}
            for pt in points:
                try:
                    jid = int(pt.id)
                    jx = float(pt.x)
                    jy = float(pt.y)
                    jvis = _parse_visibility(getattr(pt, "is_visible", 0))
                    if np.isfinite(jx) and np.isfinite(jy):
                        joint_map[jid] = (jx, jy, jvis)
                except (AttributeError, ValueError, TypeError):
                    continue

            scale_val = getattr(rect, "scale", 1.5)
            try:
                scale = float(scale_val) if np.size(scale_val) == 1 else 1.5
                if not np.isfinite(scale) or scale <= 0:
                    scale = 1.5
            except (ValueError, TypeError):
                scale = 1.5

            # Üst gövde referans noktaları (kutu merkezini insanın üst gövdesine oturtmak için)
            ctx_pts = [
                (joint_map[cid][0], joint_map[cid][1])
                for cid in UPPER_CONTEXT_IDS
                if cid in joint_map
            ]

            # Aday 1: Sağ Kol (12: Omuz, 11: Dirsek, 10: Bilek) üçü de mevcut ve görünür (is_visible == 1)
            for side_tag, arm_ids, do_flip in (
                ("R", RIGHT_ARM_IDS, False),
                ("L", LEFT_ARM_IDS, True),
            ):
                if all((jid in joint_map and joint_map[jid][2] == 1) for jid in arm_ids):
                    arm_xy = [(joint_map[jid][0], joint_map[jid][1]) for jid in arm_ids]
                    all_ref = np.array(arm_xy + ctx_pts, dtype=np.float64)

                    min_xy = all_ref.min(axis=0)
                    max_xy = all_ref.max(axis=0)
                    cx, cy = 0.5 * (min_xy + max_xy)
                    span = float(max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]))
                    box_size = float(max(span * 1.52, scale * 200.0 * 0.56))

                    # Çok küçük/uzak arka plan kişilerini ele (kalite filtresi)
                    if box_size < 68.0:
                        stats["filtered_invisible_or_missing"] += 1
                        continue

                    by_image[img_name].append(
                        {
                            "person_idx": r_idx,
                            "side": side_tag,
                            "flip_horizontal": do_flip,
                            "center": (float(cx), float(cy)),
                            "box_size": box_size,
                            "arm_xy": arm_xy,
                            "group_key": group_key,
                        }
                    )
                    stats["valid_arm_candidates"] += 1
                else:
                    stats["filtered_invisible_or_missing"] += 1

    print(
        f"      Toplam Görsel: {stats['total_images_in_mat']} | "
        f"Kişi Kaydı: {stats['total_person_rects']} | "
        f"Filtre Sonrası Temiz Kol Örneği Adayı: {stats['valid_arm_candidates']} ({len(by_image)} benzersiz fotoğraf)"
    )
    return by_image, stats


def crop_square_upper_body(
    img_bgr: np.ndarray,
    center: Tuple[float, float],
    box_size: float,
    arm_xy: List[Tuple[float, float]],
    out_size: int = 256,
    flip_horizontal: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]:
    """
    1:1 en-boy oranını bozmadan (açıların bozulmaması için şart!) kare üst gövde kırpımı yapar.
    Görüntü sınırları dışına taşan kısımları kenar yansıtma/doldurma ile tamamlar.
    """
    h, w = img_bgr.shape[:2]
    half = 0.5 * box_size
    x1 = int(round(center[0] - half))
    y1 = int(round(center[1] - half))
    side = max(int(round(box_size)), 32)
    x2 = x1 + side
    y2 = y1 + side

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        padded = cv2.copyMakeBorder(
            img_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
        crop = padded[y1 + pad_top : y2 + pad_top, x1 + pad_left : x2 + pad_left]
    else:
        crop = img_bgr[y1:y2, x1:x2]

    if crop.size == 0 or crop.shape[0] != side or crop.shape[1] != side:
        return None

    resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR)

    pts = np.array(arm_xy, dtype=np.float32)
    pts[:, 0] = (pts[:, 0] - x1) * (out_size / float(side))
    pts[:, 1] = (pts[:, 1] - y1) * (out_size / float(side))

    if flip_horizontal:
        resized = cv2.flip(resized, 1)
        pts[:, 0] = (out_size - 1.0) - pts[:, 0]

    # Tüm 3 eklemin kırpılan kare içinde güvenli bölgede olduğunu doğrula
    if np.any(pts < 4.0) or np.any(pts > (out_size - 4.0)):
        return None

    raw_box = (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
    return resized, pts, raw_box


def assign_split_by_group(group_key: str) -> str:
    """Video grubu bazında deterministik %80 Train / %10 Val / %10 Test ayrımı."""
    digest = hashlib.md5(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "little") % 100
    if bucket < 80:
        return "train"
    elif bucket < 90:
        return "val"
    return "test"


def save_preprocessing_showcase(examples: List[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray, np.ndarray]], out_path: Path) -> None:
    """Sunum Slayt 1-2 için 'Ham Kalabalık Fotoğraf vs 256x256 Kırpılmış İskeletli Üst Gövde' görseli üretir."""
    if not examples:
        return
    rows = []
    for raw_bgr, (bx1, by1, bx2, by2), crop_bgr, joints_px in examples[:4]:
        # Sol: Ham fotoğraf + sarı kırpım kutusu (yüksekliği 256 piksele ölçeklenmiş)
        rh, rw = raw_bgr.shape[:2]
        raw_vis = raw_bgr.copy()
        cv2.rectangle(raw_vis, (bx1, by1), (bx2, by2), (0, 210, 255), max(2, rh // 140))
        new_w = max(int(round(rw * (256.0 / rh))), 256)
        raw_resized = cv2.resize(raw_vis, (min(new_w, 440), 256), interpolation=cv2.INTER_AREA)
        if raw_resized.shape[1] < 440:
            pad_w = 440 - raw_resized.shape[1]
            raw_resized = cv2.copyMakeBorder(raw_resized, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(24, 26, 32))

        # Sağ: 256x256 kırpılmış + Omuz-Dirsek-Bilek işaretlenmiş
        crop_vis = crop_bgr.copy()
        p0, p1, p2 = [tuple(np.round(p).astype(int)) for p in joints_px]
        cv2.line(crop_vis, p0, p1, (35, 155, 255), 3, cv2.LINE_AA)
        cv2.line(crop_vis, p1, p2, (80, 235, 130), 3, cv2.LINE_AA)
        for p, col, lbl in ((p0, (30, 110, 255), "O"), (p1, (30, 215, 255), "D"), (p2, (70, 240, 110), "B")):
            cv2.circle(crop_vis, p, 6, (15, 15, 20), -1, cv2.LINE_AA)
            cv2.circle(crop_vis, p, 4, col, -1, cv2.LINE_AA)
            cv2.putText(crop_vis, lbl, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        arrow = np.full((256, 56, 3), (24, 26, 32), dtype=np.uint8)
        cv2.putText(arrow, "-->", (8, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 210, 90), 2, cv2.LINE_AA)
        rows.append(np.hstack([raw_resized, arrow, crop_vis]))

    canvas = np.vstack(rows)
    header = np.full((44, canvas.shape[1], 3), (32, 38, 48), dtype=np.uint8)
    cv2.putText(
        header,
        "MPII VERI ON ISLEME: Ham Fotograf (Sari Kutu)  -->  256x256 Ust Vucut Kirpimi & Gorunur Kol Eklemleri (O, D, B)",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 245, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([header, canvas]))


def stream_and_process_tar(
    tar_path: Path,
    by_image: Dict[str, List[Dict]],
    out_dir: Path,
    showcase_path: Path,
    image_size: int = 256,
) -> Dict[str, int]:
    """tar.gz arşivini tek geçişte sıralı okuyup 256x256 kırpılmış görselleri ve JSON etiketlerini kaydeder."""
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    showcase_examples = []

    print(f"[2/3] {tar_path.name} arsivi diske acilmadan akis (streaming) modunda isleniyor...")
    processed_imgs = 0

    with gzip.open(str(tar_path), mode="rb") as gz_stream, tarfile.open(fileobj=gz_stream, mode="r|") as tar:
        pbar = tqdm(desc="MPII Kirpma (256x256)", unit="img")
        for member in tar:
            if not member.isfile():
                continue
            fname = Path(member.name).name
            if fname not in by_image:
                continue

            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue

            stem = Path(fname).stem
            for cand in by_image[fname]:
                res = crop_square_upper_body(
                    img_bgr=img_bgr,
                    center=cand["center"],
                    box_size=cand["box_size"],
                    arm_xy=cand["arm_xy"],
                    out_size=image_size,
                    flip_horizontal=cand["flip_horizontal"],
                )
                if res is None:
                    continue

                crop_bgr, joints_px, raw_box = res
                out_name = f"{stem}_p{cand['person_idx']}_{cand['side']}.jpg"
                cv2.imwrite(str(images_out / out_name), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

                split_name = assign_split_by_group(cand["group_key"])
                splits[split_name].append(
                    {
                        "file": out_name,
                        "source_image": fname,
                        "side": cand["side"],
                        "flipped": cand["flip_horizontal"],
                        "joints_px": np.round(joints_px, 2).tolist(),
                    }
                )

                if len(showcase_examples) < 4 and not cand["flip_horizontal"]:
                    showcase_examples.append((img_bgr, raw_box, crop_bgr, joints_px))

            processed_imgs += 1
            pbar.update(1)
        pbar.close()

    print("[3/3] Egitim / Dogrulama / Test JSON dosyalari ve sunum gorseli kaydediliyor...")
    for sp, records in splits.items():
        with open(out_dir / f"annotations_{sp}.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    save_preprocessing_showcase(showcase_examples, showcase_path)
    return {sp: len(recs) for sp, recs in splits.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="MPII Veri Seti Ust Vucut Kirpma ve On Isleme")
    parser.add_argument(
        "--mat",
        type=str,
        default="data/raw/mpii_human_pose_v1_u12_2/mpii_human_pose_v1_u12_1.mat",
        help="MPII .mat etiket dosyasi",
    )
    parser.add_argument(
        "--tar",
        type=str,
        default="data/raw/mpii_human_pose_v1.tar.gz",
        help="MPII .tar.gz fotograf arsivi",
    )
    parser.add_argument("--out-dir", type=str, default="data/processed/mpii", help="Cikti klasoru")
    parser.add_argument("--dry-run-mat", action="store_true", help="Sadece .mat etiket filtre istatistiklerini test eder")
    args = parser.parse_args()

    mat_path = Path(args.mat)
    tar_path = Path(args.tar)
    out_dir = Path(args.out_dir)

    by_image, stats = extract_person_candidates_from_mat(mat_path)
    if args.dry_run_mat:
        print("[DRY-RUN TAMAMLANDI] .mat okuma ve filtreleme hatasiz calisti!")
        return

    if not tar_path.exists():
        raise FileNotFoundError(f"Fotograf arsivi bulunamadi: {tar_path}")

    split_counts = stream_and_process_tar(
        tar_path=tar_path,
        by_image=by_image,
        out_dir=out_dir,
        showcase_path=Path("outputs/preprocessing_showcase.png"),
    )

    summary = {**stats, "splits": split_counts}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== MPII ON ISLEME BASARIYLA TAMAMLANDI ===")
    print(f"  Train : {split_counts['train']} ornek")
    print(f"  Val   : {split_counts['val']} ornek")
    print(f"  Test  : {split_counts['test']} ornek")
    print(f"  Toplam: {sum(split_counts.values())} temiz 256x256 ust vucut ornegi!")
    print(f"  Gorsel: outputs/preprocessing_showcase.png")


if __name__ == "__main__":
    main()
