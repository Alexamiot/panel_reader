from __future__ import annotations

from dataclasses import dataclass
from typing import List

# Detection thresholds / parameters
MIN_PANEL_AREA_RATIO: float = 0.01  # discard very small blobs (< 1% of page)
MIN_PANEL_ASPECT_RATIO: float = 1.0  # allow square panels, avoid extreme shapes
MORPH_KERNEL_SIZE: int = 15  # kernel size for morphological closing

# Reading order parameters
ROW_MERGE_TOLERANCE: float = 0.07  # fraction of page height for row clustering

# PDF rendering
PDF_DPI: int = 200

# Supported image extensions
SUPPORTED_IMAGE_EXTENSIONS: List[str] = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
]

# Viewer configuration
VIEWER_WINDOW_NAME: str = "Comic Panel Viewer"
VIEWER_SCALE: float = 1.5  # zoom factor for the cropped panel display


@dataclass
class Panel:
    """
    Representation of a single detected panel.

    Coordinates are in pixel space (BGR image), with origin (0,0) at top-left.
    """

    page_index: int
    panel_id: int
    x: int
    y: int
    width: int
    height: int
    confidence: float

    # Filled by reading_order
    order_index: int | None = None
    row_index: int | None = None
    col_index: int | None = None


@dataclass
class PagePanels:
    """Detected panels and metadata for a single page."""

    page_index: int
    width: int
    height: int
    mode: str  # 'comic' or 'manga'
    panels: List[Panel]
