from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .config import (
    MIN_PANEL_AREA_RATIO,
    MORPH_KERNEL_SIZE,
    MIN_PANEL_ASPECT_RATIO,
    Panel,
)


def guess_page_mode(image: np.ndarray) -> str:
    """
    Very simple heuristic to guess page mode: 'comic' or 'manga'.

    Current implementation:
    - If width >= height: 'comic'
    - Else: 'manga'

    This is intentionally naive and documented as such.
    """
    height, width = image.shape[:2]
    if width >= height:
        return "comic"
    return "manga"


def detect_panels(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Detect panel regions on a single page image using classical CV.

    Steps:
    - Grayscale
    - Gaussian blur
    - Otsu threshold
    - Invert binary mask
    - Morphological closing to connect borders
    - External contour extraction
    - Filter by area and aspect ratio
    - Merge highly overlapping boxes

    Returns:
        List of Panel instances without reading order set.
    """
    height, width = image.shape[:2]
    image_area = float(width * height)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Invert: panels (white) become foreground
    inv = cv2.bitwise_not(thresh)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    raw_boxes: List[Tuple[int, int, int, int, float]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = float(w * h)

        if area / image_area < MIN_PANEL_AREA_RATIO:
            continue

        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        if aspect_ratio < MIN_PANEL_ASPECT_RATIO:
            continue

        confidence = min(1.0, area / image_area * 2.0)
        raw_boxes.append((x, y, w, h, confidence))

    merged_boxes = _merge_overlapping_boxes(raw_boxes)

    panels: List[Panel] = []
    for panel_id, (x, y, w, h, conf) in enumerate(merged_boxes):
        panels.append(
            Panel(
                page_index=page_index,
                panel_id=panel_id,
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                confidence=float(conf),
            )
        )

    return panels


def fallback_full_page_panel(image: np.ndarray, page_index: int) -> List[Panel]:
    """Create a single full-page panel when detection fails."""
    height, width = image.shape[:2]
    panel = Panel(
        page_index=page_index,
        panel_id=0,
        x=0,
        y=0,
        width=width,
        height=height,
        confidence=0.0,
    )
    return [panel]


def draw_panel_overlay(image: np.ndarray, panels: List[Panel]) -> np.ndarray:
    """Draw bounding boxes and order indices on a copy of the image."""
    overlay = image.copy()

    for panel in panels:
        pt1 = (panel.x, panel.y)
        pt2 = (panel.x + panel.width, panel.y + panel.height)
        cv2.rectangle(overlay, pt1, pt2, (0, 255, 0), 2)

        label = (
            f"{panel.order_index}"
            if panel.order_index is not None
            else f"id={panel.panel_id}"
        )
        cv2.putText(
            overlay,
            label,
            (panel.x + 5, panel.y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return overlay


def _merge_overlapping_boxes(
    boxes: List[Tuple[int, int, int, int, float]],
    iou_threshold: float = 0.3,
) -> List[Tuple[int, int, int, int, float]]:
    """
    Perform a simple IoU-based merging of overlapping bounding boxes.

    Args:
        boxes: list of (x, y, w, h, confidence)
        iou_threshold: IoU above which boxes are merged.

    Returns:
        List of merged boxes in the same (x, y, w, h, confidence) format.
    """
    if not boxes:
        return []

    # Sort by area descending
    boxes_sorted = sorted(
        boxes, key=lambda b: b[2] * b[3], reverse=True
    )
    merged: List[Tuple[int, int, int, int, float]] = []

    while boxes_sorted:
        base = boxes_sorted.pop(0)
        bx, by, bw, bh, bconf = base
        to_merge = [base]
        remaining: List[Tuple[int, int, int, int, float]] = []

        for other in boxes_sorted:
            ox, oy, ow, oh, oconf = other
            iou = _iou((bx, by, bw, bh), (ox, oy, ow, oh))
            if iou > iou_threshold:
                to_merge.append(other)
            else:
                remaining.append(other)

        boxes_sorted = remaining

        # Merge coordinates by taking min/max extents, confidence as max
        xs = [b[0] for b in to_merge]
        ys = [b[1] for b in to_merge]
        x2s = [b[0] + b[2] for b in to_merge]
        y2s = [b[1] + b[3] for b in to_merge]
        confs = [b[4] for b in to_merge]

        mx = min(xs)
        my = min(ys)
        mx2 = max(x2s)
        my2 = max(y2s)

        merged.append(
            (mx, my, mx2 - mx, my2 - my, max(confs))
        )

    return merged


def _iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Compute IoU between two boxes (x, y, w, h)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    area_a = float(aw * ah)
    area_b = float(bw * bh)

    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0

    return inter_area / union_area
