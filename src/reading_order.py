from __future__ import annotations

from typing import List, Dict

import numpy as np

from .config import ROW_MERGE_TOLERANCE, Panel


def assign_reading_order(
    panels: List[Panel],
    mode: str,
    image_shape: tuple[int, int, int] | tuple[int, int],
) -> List[Panel]:
    """
    Assign reading order indices and row/column indices to panels.

    Algorithm:
    - Compute panel centers.
    - Cluster panels into rows based on y-center proximity.
    - Within each row, sort by x-center:
      - comic: ascending (left -> right)
      - manga: descending (right -> left)
    - Assign order_index sequentially per page.

    Args:
        panels: list of Panel instances for a single page.
        mode: 'comic' or 'manga'.
        image_shape: NumPy-style image shape (H, W[, C]) of the page.

    Returns:
        New list of Panel objects with order_index, row_index and col_index set.
    """
    if not panels:
        return panels

    height = int(image_shape[0])
    tol = ROW_MERGE_TOLERANCE * height

    # Compute centers
    centers_y = np.array(
        [p.y + p.height / 2.0 for p in panels], dtype=float
    )

    # Sort by y-center
    sorted_indices = np.argsort(centers_y)
    rows: List[List[int]] = []
    current_row: List[int] = []
    current_row_y: float | None = None

    for idx in sorted_indices:
        y = centers_y[idx]
        if current_row_y is None:
            current_row_y = y
            current_row = [idx]
        else:
            if abs(y - current_row_y) <= tol:
                current_row.append(idx)
                current_row_y = (current_row_y * (len(current_row) - 1) + y) / len(
                    current_row
                )
            else:
                rows.append(current_row)
                current_row = [idx]
                current_row_y = y
    if current_row:
        rows.append(current_row)

    # For each row, sort panels by x-center according to mode
    panel_map: Dict[int, Panel] = {i: panels[i] for i in range(len(panels))}
    order_counter = 0
    result: List[Panel] = []

    for row_index, row in enumerate(rows):
        # Extract x-centers
        xs = [
            panel_map[i].x + panel_map[i].width / 2.0
            for i in row
        ]
        xs_arr = np.array(xs, dtype=float)
        if mode == "manga":
            sort_idx = np.argsort(-xs_arr)  # right -> left
        else:
            sort_idx = np.argsort(xs_arr)  # left -> right

        for col_position, local_idx in enumerate(sort_idx):
            panel_idx = row[local_idx]
            panel = panel_map[panel_idx]
            panel.row_index = row_index
            panel.col_index = col_position
            panel.order_index = order_counter
            result.append(panel)
            order_counter += 1

    # Sort result by order_index before returning
    result_sorted = sorted(result, key=lambda p: p.order_index or 0)
    return result_sorted
