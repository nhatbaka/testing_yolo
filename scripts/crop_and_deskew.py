"""OpenCV deskewing, Pin-1 orientation resolution, and CLAHE enhancement for IC markings.

Designed to work directly with Ultralytics YOLO26-OBB `result.obb.xywhr` outputs:
- Crops rotated `marking_region` from the original high-resolution frame.
- Uses detected `pin1_dot` position to resolve the 180-degree OBB orientation ambiguity.
- Applies CLAHE contrast enhancement for low-contrast laser-etched IC markings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class OBBDetection:
    cls_id: int
    cls_name: str
    conf: float
    cx: float
    cy: float
    w: float
    h: float
    angle_rad: float  # Ultralytics xywhr rotation in radians

    @property
    def angle_deg(self) -> float:
        return math.degrees(self.angle_rad)


def crop_rotated_box(
    image: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
    angle_rad: float,
    pad_ratio: float = 0.08,
) -> np.ndarray:
    """Deskew and crop a rotated rectangle so the longer side is horizontal."""
    angle_deg = math.degrees(angle_rad)
    crop_w, crop_h = w, h

    # Ensure horizontal orientation (width >= height) for single/multi-line IC text
    if crop_h > crop_w:
        crop_w, crop_h = crop_h, crop_w
        angle_deg += 90.0

    crop_w = max(8, int(round(crop_w * (1.0 + pad_ratio))))
    crop_h = max(8, int(round(crop_h * (1.0 + pad_ratio))))

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    # Shift rotated box center to the center of the output crop
    rot_mat[0, 2] += (crop_w / 2.0) - cx
    rot_mat[1, 2] += (crop_h / 2.0) - cy

    crop = cv2.warpAffine(
        image,
        rot_mat,
        (crop_w, crop_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop


def resolve_upright_with_pin1(
    crop: np.ndarray,
    marking_box: OBBDetection,
    pin1_dot: OBBDetection | None,
    pin1_expected_left: bool = True,
) -> tuple[np.ndarray, bool]:
    """Use Pin-1 dot position relative to the rotated marking box to fix 180-deg flip.

    Standard IC convention: when reading package marking upright (left-to-right),
    Pin-1 notch/dot is on the left side (typically bottom-left for DIP/SOIC/TSSOP).

    Returns:
        (upright_crop, was_flipped_180)
    """
    if pin1_dot is None:
        return crop, False

    angle_deg = marking_box.angle_deg
    if marking_box.h > marking_box.w:
        angle_deg += 90.0
    theta = math.radians(-angle_deg)

    # Transform pin1_dot center into the deskewed local frame centered at marking_box
    dx = pin1_dot.cx - marking_box.cx
    dy = pin1_dot.cy - marking_box.cy
    local_x = dx * math.cos(theta) - dy * math.sin(theta)

    needs_flip = (local_x > 0) if pin1_expected_left else (local_x < 0)
    if needs_flip:
        return cv2.rotate(crop, cv2.ROTATE_180), True
    return crop, False


def enhance_laser_marking(
    crop_bgr: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance low-contrast laser-etched text on black epoxy IC packages using CLAHE."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(gray)
    # Mild bilateral filter preserves character edges while suppressing epoxy grain
    denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)
    return denoised


def extract_marking_crops_from_result(
    orig_image: np.ndarray,
    ultralytics_result,
    marking_class: str = "marking_region",
    pin1_class: str = "pin1_dot",
) -> list[dict]:
    """Parse a single Ultralytics YOLO26-OBB result and return enhanced marking crops."""
    if ultralytics_result.obb is None or len(ultralytics_result.obb) == 0:
        return []

    names = ultralytics_result.names
    xywhr = ultralytics_result.obb.xywhr.cpu().numpy()
    confs = ultralytics_result.obb.conf.cpu().numpy()
    clss = ultralytics_result.obb.cls.cpu().numpy().astype(int)

    dets = [
        OBBDetection(
            cls_id=int(c),
            cls_name=str(names[int(c)]),
            conf=float(cf),
            cx=float(b[0]),
            cy=float(b[1]),
            w=float(b[2]),
            h=float(b[3]),
            angle_rad=float(b[4]),
        )
        for b, cf, c in zip(xywhr, confs, clss)
    ]

    markings = [d for d in dets if d.cls_name == marking_class]
    pin1s = [d for d in dets if d.cls_name == pin1_class]

    outputs = []
    for m in markings:
        nearest_pin1 = None
        if pin1s:
            nearest_pin1 = min(
                pin1s,
                key=lambda p: (p.cx - m.cx) ** 2 + (p.cy - m.cy) ** 2,
            )
        raw_crop = crop_rotated_box(orig_image, m.cx, m.cy, m.w, m.h, m.angle_rad)
        upright_crop, flipped = resolve_upright_with_pin1(raw_crop, m, nearest_pin1)
        enhanced = enhance_laser_marking(upright_crop)
        outputs.append(
            {
                "marking_det": m,
                "pin1_det": nearest_pin1,
                "flipped_180": flipped,
                "crop_bgr": upright_crop,
                "crop_enhanced": enhanced,
            }
        )
    return outputs
