from __future__ import annotations

from typing import List, Tuple
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import canny
from skimage.transform import probabilistic_hough_line
from skimage.color import rgb2gray

from .config import (
    MIN_PANEL_AREA_RATIO,
    MIN_PANEL_ASPECT_RATIO,
    MORPH_KERNEL_SIZE,
    Panel,
)

# Try to import YOLO dependencies
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Model configuration
TRAINED_MODEL_REPO = "mosesb/best-comic-panel-detection"
TRAINED_MODEL_FILE = "best.pt"
MODEL_URL = f"https://huggingface.co/{TRAINED_MODEL_REPO}/resolve/main/{TRAINED_MODEL_FILE}"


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


def detect_panels_yolo(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Detect panels using trained YOLO model for comic panel detection.

    Uses the mosesb/best-comic-panel-detection model from Hugging Face
    (https://huggingface.co/mosesb/best-comic-panel-detection)
    which has 98.5% mAP50-95 accuracy on comic panel detection.

    This is a completely local, open-source model with no API requirements.

    Returns:
        List of Panel instances without reading order set.
    """
    if not YOLO_AVAILABLE:
        return []

    try:
        # Try to load the trained comic panel detection model
        model_path = _get_trained_model_path()
        if model_path and model_path.exists():
            model = YOLO(str(model_path))
        else:
            # Fallback to generic YOLO if trained model not available
            print("Trained comic panel model not found, using generic YOLO fallback", file=__import__('sys').stderr)
            return _detect_panels_yolo_fallback(image, page_index)

        # Run inference with optimized settings for comic panels
        results = model(image, conf=0.3, iou=0.4, max_det=20)  # Lower confidence, higher IoU for comics

        panels = []
        height, width = image.shape[:2]
        image_area = float(width * height)

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()

                    # Convert to our format
                    x, y = int(x1), int(y1)
                    w, h = int(x2 - x1), int(y2 - y1)
                    area = float(w * h)

                    # For trained comic model, be less restrictive since it's already trained for panels
                    if area / image_area > 0.01 and area / image_area < 0.95:  # Reasonable size range
                        if w > 10 and h > 10:  # Minimum size
                            panels.append(Panel(
                                page_index=page_index,
                                panel_id=len(panels),
                                x=x,
                                y=y,
                                width=w,
                                height=h,
                                confidence=float(conf),
                            ))

        # Sort by confidence
        panels.sort(key=lambda p: p.confidence, reverse=True)

        return panels

    except Exception as e:
        print(f"YOLO detection failed: {e}, falling back to generic detection", file=__import__('sys').stderr)
        return _detect_panels_yolo_fallback(image, page_index)


def _detect_panels_yolo_fallback(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Fallback YOLO detection using generic object detection.
    This is less accurate but works without specific training.
    """
    try:
        # Load YOLOv8 model - this will detect general objects
        model = YOLO('yolov8x.pt')

        # Run inference with very low confidence to catch more objects
        results = model(image, conf=0.1, iou=0.3)

        panels = []
        height, width = image.shape[:2]
        image_area = float(width * height)

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())

                    # Convert to our format
                    x, y = int(x1), int(y1)
                    w, h = int(x2 - x1), int(y2 - y1)
                    area = float(w * h)

                    # Filter for objects that might be panels (rectangular, reasonable size)
                    if _is_potential_panel(x, y, w, h, width, height, area, image_area):
                        # Lower confidence for non-panel objects
                        adjusted_conf = conf * 0.5  # Penalize non-panel detections
                        panels.append(Panel(
                            page_index=page_index,
                            panel_id=len(panels),
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=adjusted_conf,
                        ))

        # Sort by confidence and take top detections
        panels.sort(key=lambda p: p.confidence, reverse=True)
        panels = panels[:10]  # Limit to top 10 potential panels

        return panels

    except Exception as e:
        print(f"YOLO fallback failed: {e}", file=__import__('sys').stderr)
        return []

    try:
        # Load YOLOv8 model (can be upgraded to YOLOv12 if available)
        model = YOLO('yolov8x.pt')  # Use largest model for best detection

        # Run inference
        results = model(image, conf=0.3, iou=0.5)  # Lower confidence for panel detection

        panels = []
        height, width = image.shape[:2]
        image_area = float(width * height)

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()

                    # Convert to our format
                    x, y = int(x1), int(y1)
                    w, h = int(x2 - x1), int(y2 - y1)
                    area = float(w * h)

                    # Filter detections that could be panels
                    if _is_potential_panel(x, y, w, h, width, height, area, image_area):
                        panels.append(Panel(
                            page_index=page_index,
                            panel_id=len(panels),
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=float(conf),
                        ))

        # If YOLO found panels, refine them
        if panels:
            panels = _refine_yolo_panels(panels, image)

        return panels

    except Exception as e:
        print(f"YOLO detection failed: {e}", file=__import__('sys').stderr)
        return []


def _is_potential_panel(x: int, y: int, w: int, h: int, img_w: int, img_h: int, area: float, img_area: float) -> bool:
    """Check if a detected bounding box could be a comic panel."""
    # Size constraints
    if area / img_area < 0.05:  # Too small
        return False
    if area / img_area > 0.9:  # Too large (probably whole image)
        return False

    # Aspect ratio constraints (panels are usually rectangular)
    aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
    if aspect_ratio > 6.0:  # Too extreme aspect ratio
        return False

    # Position constraints (panels shouldn't be too close to edges in a way that suggests they're not panels)
    margin = 0.05  # 5% margin
    if x < img_w * margin and y < img_h * margin and (x + w) > img_w * (1 - margin) and (y + h) > img_h * (1 - margin):
        return False  # Probably the whole image

    return True


def _refine_yolo_panels(panels: List[Panel], image: np.ndarray) -> List[Panel]:
    """Refine YOLO-detected panels using image processing."""
    refined_panels = []

    for panel in panels:
        # Extract panel region
        panel_img = image[panel.y:panel.y+panel.height, panel.x:panel.x+panel.width]

        # Try to refine the bounding box using edge detection
        refined_box = _refine_panel_bbox(panel_img, panel.x, panel.y)

        if refined_box:
            x, y, w, h = refined_box
            refined_panels.append(Panel(
                page_index=panel.page_index,
                panel_id=len(refined_panels),
                x=x,
                y=y,
                width=w,
                height=h,
                confidence=panel.confidence,
            ))
        else:
            refined_panels.append(panel)

    return refined_panels


def _refine_panel_bbox(panel_img: np.ndarray, offset_x: int, offset_y: int) -> Tuple[int, int, int, int] | None:
    """Refine panel bounding box using edge detection."""
    if panel_img.size == 0:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(panel_img, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Find the largest contour (likely the panel border)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Add offset back
    return (offset_x + x, offset_y + y, w, h)


def detect_panels_line_based(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Detect panels using line-based segmentation (ComicPanelSegmentation approach).

    This method:
    1. Uses Canny edge detection to find all edges
    2. Applies Probabilistic Hough Transform to detect straight lines
    3. Filters and merges lines to identify panel borders
    4. Extracts panels based on cutting lines

    Returns:
        List of Panel instances without reading order set.
    """
    height, width = image.shape[:2]
    image_area = float(width * height)

    # Convert to grayscale for edge detection
    grayscale = rgb2gray(image)

    # Canny edge detection
    edges = canny(grayscale)

    # Probabilistic Hough Transform to detect lines
    # Parameters tuned for comic panel detection
    lines = probabilistic_hough_line(edges, threshold=70, line_length=60, line_gap=1)

    # Filter lines to keep only horizontal and vertical (orthogonal) lines
    segment_lines = []
    for line in lines:
        line_angle = _calculate_line_angle(line)
        if (abs(line_angle - 90) <= 0) or (abs(line_angle - 0) <= 0):  # horizontal or vertical
            segment_lines.append(line)

    if not segment_lines:
        return []

    # Merge collinear lines
    merged_lines = _merge_collinear_lines(segment_lines, width, height)

    # Filter lines by length and position to get cutting lines
    cutting_lines = _filter_cutting_lines(merged_lines, width, height)

    # Extract panels from cutting lines
    panels = _extract_panels_from_lines(image, cutting_lines, page_index, image_area)

    return panels


def detect_panels(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Detect panel regions using multiple approaches.

    Priority order:
    1. YOLO-based detection (deep learning approach)
    2. Line-based detection (ComicPanelSegmentation approach)
    3. Threshold-based detection (improved classical CV)
    4. Grid-based fallback

    Returns:
        List of Panel instances without reading order set.
    """
    # Try YOLO detection first (deep learning approach)
    yolo_panels = detect_panels_yolo(image, page_index)
    if yolo_panels:
        return yolo_panels

    # Try line-based detection (ComicPanelSegmentation approach)
    line_based_panels = detect_panels_line_based(image, page_index)
    if line_based_panels:
        return line_based_panels

    # Fall back to threshold-based detection
    return detect_panels_threshold_based(image, page_index)


def detect_panels_threshold_based(image: np.ndarray, page_index: int) -> List[Panel]:
    """
    Detect panel regions using threshold-based classical CV.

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


def _calculate_line_angle(line) -> float:
    """Calculate the angle of a line in degrees."""
    p0, p1 = line
    x0, y0 = p0
    x1, y1 = p1
    if x1 - x0 == 0:  # vertical line
        angle_rad = np.arctan(np.inf)
    else:
        angle_rad = np.arctan((y1 - y0) / (x1 - x0))
    angle = angle_rad * 180 / math.pi
    return angle


def _merge_collinear_lines(lines: List, width: int, height: int) -> List:
    """Merge collinear lines that are close together."""
    merged_lines = lines.copy()

    # Merge horizontal lines
    horizontal_lines = [line for line in merged_lines if _calculate_line_angle(line) < 45]
    merged_horizontal = _merge_parallel_lines(horizontal_lines, 1, width)  # orientation=1 for horizontal

    # Merge vertical lines
    vertical_lines = [line for line in merged_lines if _calculate_line_angle(line) > 45]
    merged_vertical = _merge_parallel_lines(vertical_lines, 0, height)  # orientation=0 for vertical

    return merged_horizontal + merged_vertical


def _merge_parallel_lines(lines: List, orientation: int, max_distance: int) -> List:
    """Merge parallel lines that are close together."""
    if not lines:
        return []

    merged = []
    lines_copy = lines.copy()

    while lines_copy:
        base_line = lines_copy.pop(0)
        to_merge = [base_line]

        remaining = []
        for other_line in lines_copy:
            if _lines_are_collinear(base_line, other_line, orientation):
                merged_line = _merge_two_lines(base_line, other_line, orientation, max_distance)
                if merged_line != base_line:
                    to_merge.append(other_line)
                    base_line = merged_line
                else:
                    remaining.append(other_line)
            else:
                remaining.append(other_line)

        lines_copy = remaining
        merged.append(base_line)

    return merged


def _lines_are_collinear(line1, line2, orientation: int) -> bool:
    """Check if two lines are collinear."""
    (p1r, p1c), (p2r, p2c) = line1
    (par, pac), (pbr, pbc) = line2

    if orientation:  # horizontal
        return (p1r == par) and (p2r == pbr)
    else:  # vertical
        return (p1c == pac) and (p2c == pbc)


def _merge_two_lines(line1, line2, orientation: int, distance: int):
    """Merge two collinear lines if they are close enough."""
    # Extract points
    points = []
    points.extend([line1[0], line1[1], line2[0], line2[1]])

    # Sort by appropriate coordinate
    if orientation:  # horizontal, sort by column
        points.sort(key=lambda p: p[1])
    else:  # vertical, sort by row
        points.sort(key=lambda p: p[0])

    # Check if lines are close enough to merge
    if orientation:  # horizontal
        gap = points[2][1] - points[1][1]  # gap between inner points
        if gap <= distance:
            return (points[0], points[3])  # return outer points
    else:  # vertical
        gap = points[2][0] - points[1][0]  # gap between inner points
        if gap <= distance:
            return (points[0], points[3])  # return outer points

    return line1  # no merge


def _filter_cutting_lines(lines: List, width: int, height: int) -> List:
    """Filter lines to get cutting lines (panel borders)."""
    cutting_lines = []

    # Dynamic parameters based on image size
    width_border = int(0.1 * width)  # 10% border
    height_border = int(0.09 * height)  # 9% border
    hor_line_length = int(0.4 * width)  # 40% of width
    ver_line_length = int(0.22 * height)  # 22% of height

    for line in lines:
        angle = _calculate_line_angle(line)
        line_length = _line_length(line)

        # Filter by angle and length
        if ((angle < 45 and line_length >= hor_line_length) or
            (angle > 45 and line_length >= ver_line_length)):

            # Filter by position (avoid borders)
            p0, p1 = line
            if angle < 45:  # horizontal
                if height_border <= p0[0] <= height - height_border:
                    cutting_lines.append(line)
            else:  # vertical
                if width_border <= p0[1] <= width - width_border:
                    cutting_lines.append(line)

    return cutting_lines


def _line_length(line) -> float:
    """Calculate the length of a line."""
    (a, b), (c, d) = line
    return max(abs(a - c), abs(b - d))


def _extract_panels_from_lines(image: np.ndarray, cutting_lines: List, page_index: int, image_area: float) -> List[Panel]:
    """Extract panels from cutting lines."""
    height, width = image.shape[:2]

    # Separate horizontal and vertical cutting lines
    horizontal_lines = []
    vertical_lines = []

    for line in cutting_lines:
        angle = _calculate_line_angle(line)
        if angle < 45:  # horizontal
            p0, p1 = line
            horizontal_lines.append(p0[0])  # y-coordinate
        else:  # vertical
            p0, p1 = line
            vertical_lines.append((p0[1], min(p0[0], p1[0]), max(p0[0], p1[0])))  # (x, y_min, y_max)

    # Sort and deduplicate
    horizontal_lines = sorted(list(set(horizontal_lines)))
    vertical_lines.sort(key=lambda x: x[0])

    # Add image boundaries
    horizontal_lines.insert(0, 0)
    horizontal_lines.append(height - 1)

    panels = []

    # Extract panels row by row
    for i in range(len(horizontal_lines) - 1):
        y1, y2 = horizontal_lines[i], horizontal_lines[i + 1]

        # Find vertical cuts for this row
        vertical_cuts = _get_vertical_cuts(y1, y2, vertical_lines)
        vertical_cuts.insert(0, 0)
        vertical_cuts.append(width - 1)

        # Extract panels in this row
        for j in range(len(vertical_cuts) - 1):
            x1, x2 = vertical_cuts[j], vertical_cuts[j + 1]

            # Create panel
            panel_width = x2 - x1
            panel_height = y2 - y1
            area = panel_width * panel_height

            # Basic filtering
            if area / image_area < 0.01:  # too small
                continue
            if panel_width < 20 or panel_height < 20:  # too thin
                continue

            confidence = min(1.0, area / image_area * 2.0)

            panel = Panel(
                page_index=page_index,
                panel_id=len(panels),
                x=x1,
                y=y1,
                width=panel_width,
                height=panel_height,
                confidence=confidence,
            )
            panels.append(panel)

    return panels


def _get_vertical_cuts(y1: int, y2: int, vertical_lines: List) -> List[int]:
    """Get vertical cutting positions for a given row."""
    cuts = []
    for x, y_min, y_max in vertical_lines:
        # Check if this vertical line spans the current row
        if y_min <= y1 and y_max >= y2:
            cuts.append(x)
    return sorted(list(set(cuts)))


def _get_trained_model_path() -> Path | None:
    """
    Get the path to the trained comic panel detection model.
    Downloads the model if it doesn't exist locally.

    Returns:
        Path to the model file, or None if download fails.
    """
    try:
        from pathlib import Path
        import urllib.request
        import json

        models_dir = Path(__file__).parent.parent / "models"
        models_dir.mkdir(exist_ok=True)

        model_path = models_dir / TRAINED_MODEL_FILE

        if model_path.exists():
            return model_path

        # Download the model from Hugging Face
        print("Downloading trained comic panel detection model...", file=__import__('sys').stderr)

        # Get the model URL from Hugging Face API
        api_url = f"https://huggingface.co/api/models/{TRAINED_MODEL_REPO}"
        try:
            with urllib.request.urlopen(api_url) as response:
                repo_info = json.loads(response.read().decode())
        except:
            print("Failed to fetch model info from Hugging Face", file=__import__('sys').stderr)
            return None

        # Download the model file
        try:
            print(f"Downloading from {MODEL_URL}...", file=__import__('sys').stderr)
            with urllib.request.urlopen(MODEL_URL) as response:
                with open(model_path, 'wb') as f:
                    f.write(response.read())

            print(f"✓ Downloaded trained comic panel model to {model_path}", file=__import__('sys').stderr)
            print("Model: YOLOv12x trained on comic panels (98.5% mAP50-95)", file=__import__('sys').stderr)
            return model_path

        except Exception as e:
            print(f"Failed to download model: {e}", file=__import__('sys').stderr)
            print("Will fall back to generic YOLO detection", file=__import__('sys').stderr)
            return None

    except Exception as e:
        print(f"Model setup failed: {e}", file=__import__('sys').stderr)
        return None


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
