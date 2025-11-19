from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np

from .config import PagePanels
from . import io_utils
from . import panel_detection
from . import reading_order
from . import viewer
from . import mobile_viewer


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the comic panel reader."""
    parser = argparse.ArgumentParser(
        description="Detect comic/manga panels, export JSON, and optionally view them."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Input file (PDF/image) or folder of images.",
    )
    parser.add_argument(
        "--mode",
        "-m",
        type=str,
        choices=["comic", "manga", "auto"],
        default="comic",
        help="Reading mode: 'comic' (L->R), 'manga' (R->L), or 'auto'.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output JSON path.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open interactive viewer after JSON generation.",
    )
    parser.add_argument(
        "--mobile",
        action="store_true",
        help="Open interactive mobile simulator viewer.",
    )
    parser.add_argument(
        "--debug-overlays",
        action="store_true",
        help="Save additional debug overlay images (overlay images are always saved to 'overlays' directory).",
    )
    parser.add_argument(
        "--debug-dir",
        type=str,
        default=None,
        help="Directory for debug overlays (defaults to <output_dir>/debug_overlays).",
    )

    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"[ERROR] Input path does not exist: {input_path}", file=sys.stderr)
        return 1

    try:
        page_images = io_utils.load_pages(input_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to load pages: {exc}", file=sys.stderr)
        return 1

    if not page_images:
        print("[ERROR] No pages found in input.", file=sys.stderr)
        return 1

    global_mode: str = args.mode
    page_results: List[PagePanels] = []

    # Map for viewer: page_index -> image
    page_image_map: Dict[int, np.ndarray] = {}

    for page_index, image in page_images:
        if image is None:
            continue

        page_image_map[page_index] = image
        height, width = image.shape[:2]

        if global_mode == "auto":
            page_mode = panel_detection.guess_page_mode(image)
        else:
            page_mode = global_mode

        panels = panel_detection.detect_panels(image=image, page_index=page_index)

        if not panels:
            # Fallback: treat full page as a single panel
            panels = panel_detection.fallback_full_page_panel(
                image=image,
                page_index=page_index,
            )

        panels_with_order = reading_order.assign_reading_order(
            panels=panels,
            mode=page_mode,
            image_shape=image.shape,
        )

        page_results.append(
            PagePanels(
                page_index=page_index,
                width=width,
                height=height,
                mode=page_mode,
                panels=panels_with_order,
            )
        )

        # Always create overlay images with detected panels and numbers
        overlay_dir = output_path.parent / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        overlay_img = panel_detection.draw_panel_overlay(
            image=image,
            panels=panels_with_order,
        )
        overlay_path = overlay_dir / f"page_{page_index:03d}_overlay.png"
        io_utils.save_image(overlay_path, overlay_img)

        if args.debug_overlays:
            debug_dir = (
                Path(args.debug_dir)
                if args.debug_dir is not None
                else output_path.parent / "debug_overlays"
            )
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_path = debug_dir / f"page_{page_index:03d}.png"
            io_utils.save_image(debug_path, overlay_img)

    try:
        io_utils.write_json(
            output_path=output_path,
            input_path=input_path,
            global_mode=global_mode,
            pages=page_results,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to write JSON: {exc}", file=sys.stderr)
        return 1

    print(f"[INFO] JSON written to {output_path}")
    print(f"[INFO] Overlay images with panel numbers saved to {output_path.parent / 'overlays'}")

    if args.mobile:
        print("[INFO] Launching mobile viewer...")
        print("[INFO] Controls: Left/Right Arrow or On-screen buttons.")
        mobile_viewer.run_mobile_viewer(
            page_image_map=page_image_map,
            pages=page_results,
        )
    elif args.viewer:
        print("[INFO] Launching viewer. Press 'n'/'p' or arrow keys to navigate, 'q' to quit.")
        viewer.run_viewer(
            page_image_map=page_image_map,
            pages=page_results,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
