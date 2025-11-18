# AGENTS.md - Comic Panel Reader

## Build/Lint/Test Commands
- **Run**: `python -m src.main --input <path> --output <json> --mode <comic|manga|auto>`
- **Install**: `pip install -r requirements.txt`
- **Setup Models**: `python setup_yolo.py` (downloads trained model automatically)
- **Git**: Large model files (~400MB) excluded via `.gitignore`
- **No build system** - pure Python modules
- **No linting configured** - no flake8, black, mypy, or ruff setup found
- **No tests found** - no pytest, unittest, or test files in codebase

## Code Style Guidelines
- **Imports**: stdlib → third-party → local, with `from __future__ import annotations`
- **Types**: Full PEP 484 type hints required on all functions/parameters
- **Naming**: snake_case functions/variables, PascalCase classes, UPPER_SNAKE_CASE constants
- **Data structures**: Use dataclasses with type hints
- **Error handling**: try/except with specific stderr messages, avoid bare except
- **Docstrings**: Google-style with descriptions for public functions
- **File ops**: Use pathlib.Path, not os.path
- **CLI**: argparse with descriptive help text
- **Line length**: No explicit limit, keep readable
- **Comments**: Minimal, only when code intent unclear
- **Panel Detection**: Multi-method approach (mosesb/best-comic-panel-detection YOLOv12x → generic YOLO → line-based → threshold-based → grid fallback)</content>
<parameter name="filePath">D:/Documents/MySmartBook/testing_features/panel_reader/AGENTS.md