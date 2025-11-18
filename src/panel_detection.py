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
    Detect panel regions on a single page image using improved classical CV.

    Steps:
    - Grayscale conversion
    - Adaptive thresholding to handle varying lighting
    - Morphological operations to clean up and separate panels
    - Contour detection with improved filtering
    - Panel border detection using edge analysis
    - Merge overlapping boxes

    Returns:
        List of Panel instances without reading order set.
    """
    height, width = image.shape[:2]
    image_area = float(width * height)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply adaptive thresholding instead of global Otsu for better local contrast handling
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    # Additional morphological operations to better separate panels
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))

    # Clean up noise
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_small, iterations=1)
    # Close gaps in panel borders
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_large, iterations=2)

    # Try to detect panel borders using edge detection
    edges = cv2.Canny(gray, 50, 150)
    # Dilate edges to make borders thicker
    edges_dilated = cv2.dilate(edges, kernel_small, iterations=1)

    # Combine threshold result with edge information
    combined = cv2.bitwise_or(closed, edges_dilated)

    # Fill holes in detected regions
    filled = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_large, iterations=1)

    contours, _ = cv2.findContours(
        filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    raw_boxes: List[Tuple[int, int, int, int, float]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = float(w * h)

        # More lenient area filtering - panels can be smaller
        if area / image_area < 0.01:  # Reduced from 0.02
            continue

        # Skip very small regions that are likely noise
        if w < 20 or h < 20:
            continue

        # More lenient aspect ratio - allow more rectangular shapes
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        if aspect_ratio > 8.0:  # Allow very thin panels but not too extreme
            continue

        # Check if the contour is reasonably rectangular (panel-like)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter > 0:
            rectangularity = 4 * np.pi * area / (perimeter * perimeter)
            if rectangularity < 0.3:  # Skip non-rectangular shapes
                continue

        # Calculate confidence based on rectangularity and size
        confidence = min(1.0, rectangularity * (area / image_area) * 3.0)
        raw_boxes.append((x, y, w, h, confidence))

    # If no panels found with the main method, try a fallback approach
    if not raw_boxes:
        raw_boxes = _fallback_panel_detection(gray, image_area)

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


def _fallback_panel_detection(gray: np.ndarray, image_area: float) -> List[Tuple[int, int, int, int, float]]:
    """
    Fallback panel detection using line detection to find panel borders.
    """
    # Use Hough line detection to find straight lines (panel borders)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=50, maxLineGap=10)

    if lines is None:
        return []

    # Extract horizontal and vertical lines
    h_lines = []
    v_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(y2 - y1) < abs(x2 - x1):  # More horizontal
            h_lines.append((min(y1, y2), max(y1, y2), min(x1, x2), max(x1, x2)))
        else:  # More vertical
            v_lines.append((min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)))

    # Find intersections to create panel regions
    boxes = []
    height, width = gray.shape

    # Simple grid-based approach: divide page into potential panel regions
    # This is a basic fallback when line detection doesn't work well
    if len(h_lines) >= 2 and len(v_lines) >= 2:
        # Sort lines
        h_lines.sort(key=lambda x: x[0])  # Sort by y position
        v_lines.sort(key=lambda x: x[0])  # Sort by x position

        # Create panels from line intersections
        for i in range(len(h_lines) - 1):
            for j in range(len(v_lines) - 1):
                y1 = h_lines[i][1]
                y2 = h_lines[i+1][0]
                x1 = v_lines[j][1]
                x2 = v_lines[j+1][0]

                w = x2 - x1
                h = y2 - y1

                if w > 50 and h > 50 and w * h / image_area > 0.05:
                    boxes.append((x1, y1, w, h, 0.5))

    # If line-based approach fails, try a simple grid division
    if not boxes:
        boxes = _grid_based_detection(width, height, image_area)

    return boxes


def _grid_based_detection(width: int, height: int, image_area: float) -> List[Tuple[int, int, int, int, float]]:
    """
    Simple grid-based panel detection as last resort.
    """
    boxes = []

    # Try different grid layouts
    layouts = [
        (2, 2),  # 2x2 grid
        (1, 3),  # 1 row, 3 columns
        (3, 1),  # 3 rows, 1 column
        (2, 3),  # 2x3 grid
        (3, 2),  # 3x2 grid
    ]

    for rows, cols in layouts:
        panel_width = width // cols
        panel_height = height // rows

        for r in range(rows):
            for c in range(cols):
                x = c * panel_width
                y = r * panel_height
                w = panel_width if c < cols - 1 else width - x
                h = panel_height if r < rows - 1 else height - y

                if w * h / image_area > 0.08:  # Only include reasonably sized panels
                    boxes.append((x, y, w, h, 0.3))

        if boxes:  # If this layout produces panels, use it
            break

    return boxes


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
