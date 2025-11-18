from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import PagePanels, Panel, VIEWER_WINDOW_NAME, VIEWER_SCALE


def _collect_panel_sequence(
    pages: List[PagePanels],
) -> List[Tuple[int, Panel]]:
    """
    Flatten pages into a global ordered sequence of (page_index, panel).

    Assumes order_index is set per page.
    """
    sequence: List[Tuple[int, Panel]] = []
    for page in sorted(pages, key=lambda p: p.page_index):
        sorted_panels = sorted(
            page.panels,
            key=lambda pan: pan.order_index if pan.order_index is not None else 0,
        )
        for pan in sorted_panels:
            sequence.append((page.page_index, pan))
    return sequence


def run_viewer(
    page_image_map: Dict[int, np.ndarray],
    pages: List[PagePanels],
) -> None:
    """
    Run an interactive OpenCV viewer that steps through panels.

    Controls:
    - 'n' or Right Arrow: next panel
    - 'p' or Left Arrow: previous panel
    - 'q' or ESC: quit
    """
    sequence = _collect_panel_sequence(pages)
    if not sequence:
        print("[WARN] No panels to display.")
        return

    index = 0
    max_index = len(sequence) - 1

    cv2.namedWindow(VIEWER_WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        page_idx, panel = sequence[index]
        image = page_image_map.get(page_idx)
        if image is None:
            print(f"[WARN] Missing image for page {page_idx}, skipping.")
            index = min(index + 1, max_index)
            continue

        display = _render_panel_zoom(image, panel)
        cv2.imshow(VIEWER_WINDOW_NAME, display)

        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), 27):  # 'q' or ESC
            break
        if key in (ord("n"), 83):  # 'n' or Right Arrow
            index = min(index + 1, max_index)
        elif key in (ord("p"), 81):  # 'p' or Left Arrow
            index = max(index - 1, 0)

    cv2.destroyWindow(VIEWER_WINDOW_NAME)


def _render_panel_zoom(image: np.ndarray, panel: Panel) -> np.ndarray:
    """
    Crop the panel region and scale it for comfortable viewing.

    Also overlay page/panel metadata as text.
    """
    h, w = image.shape[:2]

    x1 = max(panel.x, 0)
    y1 = max(panel.y, 0)
    x2 = min(panel.x + panel.width, w)
    y2 = min(panel.y + panel.height, h)

    if x2 <= x1 or y2 <= y1:
        # Fallback: whole image
        crop = image.copy()
    else:
        crop = image[y1:y2, x1:x2].copy()

    # Resize for viewing
    new_w = int(crop.shape[1] * VIEWER_SCALE)
    new_h = int(crop.shape[0] * VIEWER_SCALE)
    new_w = max(new_w, 400)
    new_h = max(new_h, 400)

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA,
    )

    # Overlay text
    label = (
        f"Page {panel.page_index} | Panel {panel.panel_id} "
        f"| Order {panel.order_index} | Row {panel.row_index}, Col {panel.col_index}"
    )
    cv2.putText(
        resized,
        label,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return resized
