"""Validate YOLO-OBB dataset structure, label coordinates, and render visual QA samples.

Usage:
    python scripts/check_obb_labels.py --dataset /content/dataset --vis-out /content/qa_preview --samples 15
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_NAMES = {
    0: "DIP",
    1: "SOIC",
    2: "TSSOP",
    3: "marking_region",
    4: "pin1_dot",
}
COLORS = [
    (0, 220, 0),      # DIP
    (255, 160, 0),    # SOIC
    (220, 0, 220),    # TSSOP
    (0, 220, 255),    # marking_region
    (0, 0, 255),      # pin1_dot
]


def load_class_names(dataset_dir: Path) -> dict[int, str]:
    for candidate in (dataset_dir / "data.yaml", dataset_dir / "ic_obb.yaml"):
        if candidate.exists():
            cfg = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            names = cfg.get("names")
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
            if isinstance(names, list):
                return {i: str(v) for i, v in enumerate(names)}
    return DEFAULT_NAMES


def validate_split(
    dataset_dir: Path,
    split: str,
    names: dict[int, str],
) -> tuple[list[tuple[Path, Path]], list[str], Counter[int], int]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    errors: list[str] = []
    class_counts: Counter[int] = Counter()
    pairs: list[tuple[Path, Path]] = []
    bg_images = 0

    if not img_dir.exists():
        return pairs, [f"[{split}] Missing images directory: {img_dir}"], class_counts, 0

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            bg_images += 1
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            bg_images += 1
            continue

        valid_file = True
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 9:
                errors.append(
                    f"[{split}] {lbl_path.name}:{line_no} expected 9 values "
                    f"(class + 8 coords), got {len(parts)}"
                )
                valid_file = False
                continue

            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                errors.append(f"[{split}] {lbl_path.name}:{line_no} non-numeric token")
                valid_file = False
                continue

            if cls_id not in names:
                errors.append(f"[{split}] {lbl_path.name}:{line_no} unknown class id {cls_id}")
                valid_file = False
                continue

            if any(c < -1e-4 or c > 1.0001 for c in coords):
                errors.append(
                    f"[{split}] {lbl_path.name}:{line_no} coordinates out of [0, 1]: {coords}"
                )
                valid_file = False
                continue

            class_counts[cls_id] += 1

        if valid_file:
            pairs.append((img_path, lbl_path))

    return pairs, errors, class_counts, bg_images


def render_samples(
    pairs: list[tuple[Path, Path]],
    names: dict[int, str],
    out_dir: Path,
    num_samples: int,
    seed: int = 42,
) -> int:
    if not pairs or num_samples <= 0:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample(pairs, k=min(num_samples, len(pairs)))
    saved = 0

    for img_path, lbl_path in chosen:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            cls_id = int(parts[0])
            pts = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(4, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            pts_i = np.round(pts).astype(np.int32)
            color = COLORS[cls_id % len(COLORS)]
            cv2.polylines(img, [pts_i], isClosed=True, color=color, thickness=2)
            label = names.get(cls_id, str(cls_id))
            anchor = tuple(pts_i[0])
            cv2.putText(
                img,
                label,
                (max(0, anchor[0]), max(15, anchor[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(out_dir / f"qa_{img_path.name}"), img)
        saved += 1
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate YOLO-OBB IC dataset labels.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to dataset root")
    parser.add_argument("--vis-out", type=Path, default=None, help="Optional folder for QA images")
    parser.add_argument("--samples", type=int, default=15, help="Number of QA images to render")
    args = parser.parse_args()

    names = load_class_names(args.dataset)
    print(f"Dataset: {args.dataset}")
    print(f"Classes: {names}\n")

    all_errors: list[str] = []
    train_pairs: list[tuple[Path, Path]] = []

    for split in ("train", "val", "test"):
        pairs, errs, counts, bg = validate_split(args.dataset, split, names)
        all_errors.extend(errs)
        if split == "train":
            train_pairs = pairs
        total_imgs = len(pairs) + bg
        print(f"=== Split: {split} | labeled={len(pairs)}, background={bg}, total={total_imgs} ===")
        for cls_id, cls_name in names.items():
            print(f"  - [{cls_id}] {cls_name:<15}: {counts.get(cls_id, 0)}")

    if args.vis_out is not None:
        saved = render_samples(train_pairs, names, args.vis_out, args.samples)
        print(f"\nSaved {saved} QA preview image(s) to: {args.vis_out}")

    if all_errors:
        print(f"\nFOUND {len(all_errors)} LABEL ISSUE(S):")
        for err in all_errors[:50]:
            print("  !", err)
        if len(all_errors) > 50:
            print(f"  ... and {len(all_errors) - 50} more.")
        return 1

    print("\nOK: All checked YOLO-OBB labels are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
