# Comic Panel Reader

A small CV-based Python project that detects panels in comics or manga pages, computes their reading order, exports the result as JSON, and offers a minimal viewer that zooms on each panel sequentially.

The tool supports:
- Single images (PNG, JPEG, etc.)
- Folders of images
- Multi-page PDFs (via PyMuPDF)

**Panel Detection Algorithm:**
- Uses adaptive thresholding for better local contrast handling
- Combines edge detection with morphological operations
- Filters contours by rectangularity to identify panel-like regions
- Includes fallback methods using line detection and grid-based approaches
- No deep learning required; purely classical computer vision (OpenCV)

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


## USAGE

python -m src.main --input ./examples/asterix_test.png --mode auto --output page_panels.json

This will:
- Generate a JSON file with panel detection results
- Create overlay images in an 'overlays' directory showing detected panels with reading order numbers