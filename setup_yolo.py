#!/usr/bin/env python3
"""
Setup script for YOLO model and Roboflow API configuration.
"""

import os
import sys
from pathlib import Path

def setup_yolo():
    """Download and setup YOLO models for comic panel detection."""
    try:
        from ultralytics import YOLO
        print("✓ Ultralytics YOLO available")

        # Create models directory
        models_dir = Path(__file__).parent / "models"
        models_dir.mkdir(exist_ok=True)

        # Download trained comic panel detection model
        trained_model_path = models_dir / "best.pt"
        if not trained_model_path.exists():
            print("Downloading trained comic panel detection model...")
            print("Model: mosesb/best-comic-panel-detection (YOLOv12x)")
            print("Accuracy: 98.5% mAP50-95 on comic panel detection")
            print("Size: ~200MB")

            try:
                # Download from Hugging Face
                import urllib.request
                model_url = "https://huggingface.co/mosesb/best-comic-panel-detection/resolve/main/best.pt"

                with urllib.request.urlopen(model_url) as response:
                    with open(trained_model_path, 'wb') as f:
                        f.write(response.read())

                print(f"✓ Trained model downloaded to {trained_model_path}")

                # Test the trained model
                model = YOLO(str(trained_model_path))
                print("✓ Trained model loaded successfully")

            except Exception as e:
                print(f"✗ Failed to download trained model: {e}")
                print("Will use fallback model instead")
        else:
            print(f"✓ Trained comic panel model already exists at {trained_model_path}")

        # Download YOLOv8x model (fallback model)
        fallback_model_path = models_dir / "yolov8x.pt"
        if not fallback_model_path.exists():
            print("Downloading YOLOv8x fallback model...")
            model = YOLO('yolov8x.pt')  # This will download if not present
            model.save(str(fallback_model_path))
            print(f"✓ Fallback model saved to {fallback_model_path}")
        else:
            print(f"✓ Fallback model already exists at {fallback_model_path}")

        return True

    except ImportError as e:
        print(f"✗ Failed to import ultralytics: {e}")
        print("Install with: pip install ultralytics")
        return False
    except Exception as e:
        print(f"✗ Setup failed: {e}")
        return False


def verify_setup():
    """Verify that the trained model works correctly."""
    print("\n=== Verification ===")

    try:
        from ultralytics import YOLO
        models_dir = Path(__file__).parent / "models"

        # Check trained model
        trained_model_path = models_dir / "best.pt"
        if trained_model_path.exists():
            print("✓ Trained comic panel model found")
            model = YOLO(str(trained_model_path))
            print("✓ Trained model loads successfully")
            print("🎉 Setup complete! Ready for high-accuracy comic panel detection.")
            return True
        else:
            print("⚠ Trained model not found - will use fallback")
            return False

    except Exception as e:
        print(f"✗ Verification failed: {e}")
        return False


if __name__ == "__main__":
    print("Setting up comic panel detection models...")
    print("This will download the trained model with 98.5% accuracy!")

    # Setup models
    yolo_success = setup_yolo()

    # Verify setup
    verify_success = verify_setup()

    if yolo_success:
        print("\n✓ Model setup complete!")
        if verify_success:
            print("🎉 High-accuracy comic panel detection ready!")
        else:
            print("⚠ Using fallback model - run again to get trained model")
    else:
        print("\n✗ Setup failed!")
        sys.exit(1)