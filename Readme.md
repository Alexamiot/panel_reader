# Comic Panel Reader

A small CV-based Python project that detects panels in comics or manga pages, computes their reading order, exports the result as JSON, and offers a minimal viewer that zooms on each panel sequentially.

The tool supports:
- Single images (PNG, JPEG, etc.)
- Folders of images
- Multi-page PDFs (via PyMuPDF)

**Panel Detection Algorithm:**
- **Primary**: `mosesb/best-comic-panel-detection` YOLOv12x model (98.5% mAP50-95)
- **Fallback 1**: YOLOv8 general object detection with panel filtering
- **Fallback 2**: Line-based detection using Canny edges + Hough transform
- **Fallback 3**: Adaptive thresholding with morphological operations
- **Fallback 4**: Grid-based panel division for complex layouts
- **Completely offline** - no API keys or internet required after initial setup
- YOLO model can be fine-tuned on comic-specific datasets for better accuracy
- For custom training, use datasets like the one from the YOLOv12 Comic Panel Detection repository

---

## Features

- **Improved panel detection** using adaptive thresholding, edge detection, and morphological operations
- Panel detection on each page (bounding boxes + confidence score) with fallback methods
- Reading mode:
  - `comic`: left-to-right, top-to-bottom.
  - `manga`: right-to-left, top-to-bottom.
  - `auto`: per-page naive heuristic.
- JSON export with all pages and panels in reading order.
- Automatic overlay images showing detected panels with reading order numbers.
- Optional debug overlays (images with detected boxes drawn).
- Minimal OpenCV viewer that zooms into each panel in sequence.

---

## Installation

```bash
git clone <this-repo-url> comic_panel_reader
cd comic_panel_reader

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# Setup models (recommended for best results)
python setup_yolo.py
```

**Note**: Large model files (~400MB) are automatically excluded from git via `.gitignore`.

### Model Setup

For **best comic panel detection results**, download the trained model:

```bash
python setup_yolo.py
```

This automatically downloads the **mosesb/best-comic-panel-detection** model with **98.5% mAP50-95** accuracy!

- **Completely offline** - no API keys or internet required after setup
- **Open source and free** - hosted on Hugging Face
- **High accuracy**: 98.5% mAP50-95 on comic panel detection
- **Architecture**: YOLOv12x (state-of-the-art object detection)
- **Training data**: 234 labeled comic images
- **Model size**: ~200MB (automatically excluded from git)

## USAGE

python -m src.main --input ./examples/asterix_test.png --mode comic --output page_panels.json

This will:
- Generate a JSON file with panel detection results
- Create overlay images in an 'overlays' directory showing detected panels with reading order numbers