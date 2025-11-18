# Comic Panel Reader

A small CV-based Python project that detects panels in comics or manga pages, computes their reading order, exports the result as JSON, and offers a minimal viewer that zooms on each panel sequentially.

The tool supports:
- Single images (PNG, JPEG, etc.)
- Folders of images
- Multi-page PDFs (via PyMuPDF)

No deep learning is used; panel detection relies purely on classical computer vision (OpenCV).

---

## Features

- Panel detection on each page (bounding boxes + confidence score).
- Reading mode:
  - `comic`: left-to-right, top-to-bottom.
  - `manga`: right-to-left, top-to-bottom.
  - `auto`: per-page naive heuristic.
- JSON export with all pages and panels in reading order.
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

python -m src.main --input ./examples/asterix_test.png --mode auto --output page_panels.json --debug-overlays