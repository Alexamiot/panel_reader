from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np

from .config import PagePanels, PDF_DPI, SUPPORTED_IMAGE_EXTENSIONS


def load_pages(input_path: Path) -> List[Tuple[int, np.ndarray]]:
    """
    Load all pages as BGR images from an input path.

    Supports:
    - Single image file.
    - Folder of images.
    - PDF file.

    Returns:
        List of (page_index, image) tuples.
    """
    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix == ".pdf":
            return _load_pdf_pages(input_path)
        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            image = _load_image(input_path)
            return [(0, image)]
        msg = f"Unsupported file type: {suffix}"
        raise ValueError(msg)

    if input_path.is_dir():
        return _load_image_folder(input_path)

    msg = f"Input path is neither file nor directory: {input_path}"
    raise ValueError(msg)


def _load_image(path: Path) -> np.ndarray:
    """Load a single image as BGR NumPy array."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        msg = f"Failed to read image: {path}"
        raise RuntimeError(msg)
    return img


def _load_image_folder(folder: Path) -> List[Tuple[int, np.ndarray]]:
    """Load all supported images in a folder, sorted by name."""
    image_paths = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    pages: List[Tuple[int, np.ndarray]] = []
    for idx, path in enumerate(image_paths):
        img = _load_image(path)
        pages.append((idx, img))
    return pages


def _load_pdf_pages(path: Path) -> List[Tuple[int, np.ndarray]]:
    """Rasterize each page of a PDF to a BGR image using PyMuPDF."""
    doc = fitz.open(str(path))
    pages: List[Tuple[int, np.ndarray]] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        pix = page.get_pixmap(dpi=PDF_DPI)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        if pix.n == 4:
            # RGBA -> BGR
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            # RGB -> BGR
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            # Grayscale
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        pages.append((page_index, img_bgr))

    return pages


def write_json(
    output_path: Path,
    input_path: Path,
    global_mode: str,
    pages: Iterable[PagePanels],
) -> None:
    """
    Serialise detection results for all pages to a JSON file.

    JSON structure:

    {
      "input_path": "...",
      "global_mode": "comic|manga|auto",
      "pages": [
        {
          "page_index": int,
          "width": int,
          "height": int,
          "mode": "comic|manga",
          "panels": [
             {
               "page_index": int,
               "panel_id": int,
               "x": int, "y": int, "width": int, "height": int,
               "confidence": float,
               "order_index": int,
               "row_index": int | null,
               "col_index": int | null
             }, ...
          ]
        }, ...
      ]
    }
    """
    serialisable_pages = []
    for page in pages:
        serialisable_pages.append(
            {
                "page_index": page.page_index,
                "width": page.width,
                "height": page.height,
                "mode": page.mode,
                "panels": [asdict(p) for p in page.panels],
            }
        )

    obj = {
        "input_path": str(input_path),
        "global_mode": global_mode,
        "pages": serialisable_pages,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_image(path: Path, image: np.ndarray) -> None:
    """Save a BGR image to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        msg = f"Failed to write image: {path}"
        raise RuntimeError(msg)
