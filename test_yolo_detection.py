#!/usr/bin/env python3
"""
Test script for YOLO-based comic panel detection.
"""

from pathlib import Path
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from panel_detection import detect_panels_yolo, YOLO_AVAILABLE
    from io_utils import load_pages

    print(f"YOLO available: {YOLO_AVAILABLE}")

    if not YOLO_AVAILABLE:
        print("YOLO not available - install ultralytics: pip install ultralytics")
        sys.exit(1)

    # Check for trained model
    from pathlib import Path
    models_dir = Path(__file__).parent / "models"
    trained_model_path = models_dir / "best.pt"

    if trained_model_path.exists():
        print("✓ Trained comic panel model found (mosesb/best-comic-panel-detection)")
        print("  Accuracy: 98.5% mAP50-95 on comic panel detection")
    else:
        print("⚠ Trained model not found - will use generic YOLO fallback")
        print("For best results, run: python setup_yolo.py")

    # Test with the example image
    example_path = Path(__file__).parent / "examples" / "asterix_test.png"
    if example_path.exists():
        print(f"✓ Example image found: {example_path}")

        # Load image
        page_images = load_pages(example_path)
        if page_images:
            page_index, image = page_images[0]
            print(f"✓ Image loaded: {image.shape}")

            # Test YOLO detection
            print("Running YOLO detection...")
            panels = detect_panels_yolo(image, page_index)
            print(f"✓ YOLO detection completed: {len(panels)} panels found")

            if panels:
                print("Detected panels:")
                for i, panel in enumerate(panels):
                    print(f"  Panel {i}: ({panel.x}, {panel.y}, {panel.width}, {panel.height}) conf={panel.confidence:.2f}")
            else:
                print("⚠ No panels detected")
                print("This could be because:")
                print("  - The image doesn't contain clear comic panels")
                print("  - Roboflow API key not set (using generic YOLO)")
                print("  - Model confidence threshold too high")

        else:
            print("✗ Failed to load image")
    else:
        print(f"✗ Example image not found: {example_path}")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()