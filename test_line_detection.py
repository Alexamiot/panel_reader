#!/usr/bin/env python3
"""
Simple test script to validate the ComicPanelSegmentation implementation.
"""

from pathlib import Path
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from panel_detection import detect_panels_line_based
    from io_utils import load_pages
    print("✓ Imports successful")

    # Test with the example image
    example_path = Path(__file__).parent / "examples" / "asterix_test.png"
    if example_path.exists():
        print(f"✓ Example image found: {example_path}")

        # Load image
        page_images = load_pages(example_path)
        if page_images:
            page_index, image = page_images[0]
            print(f"✓ Image loaded: {image.shape}")

            # Test line-based detection
            panels = detect_panels_line_based(image, page_index)
            print(f"✓ Line-based detection completed: {len(panels)} panels found")

            for i, panel in enumerate(panels):
                print(f"  Panel {i}: ({panel.x}, {panel.y}, {panel.width}, {panel.height}) conf={panel.confidence:.2f}")

        else:
            print("✗ Failed to load image")
    else:
        print(f"✗ Example image not found: {example_path}")

except ImportError as e:
    print(f"✗ Import error: {e}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()