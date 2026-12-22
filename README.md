# Human Skin Detection (Multi-Color Space)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/CV-OpenCV%20%7C%20NumPy-blue.svg)]()

Modular Python computer vision tool for detecting and extracting human skin regions from images by combining explicit color-space rules across **RGB**, **HSV**, and **YCbCr**, based on *Kolkur et al., "Human Skin Detection Using RGB, HSV and YCbCr Color Models"*.

## Problem & Methodology

Single-color-space skin thresholds are sensitive to illumination changes. This implementation combines pixel-level constraints across three color models (`detectors.py`) with morphological mask cleanup (`processing.py`):

- **RGB:** `R > 95`, `G > 40`, `B > 20`, `R > G`, `R > B`, `|R - G| > 15`
- **HSV:** `H in [0, 50]`, normalized `S in [0.23, 0.68]`
- **YCbCr:** `Y > 80`, `Cb > 85`, `Cr > 135` plus linear chrominance bounds

All thresholds are centralized as dataclasses in `config.py` so rules can be tuned without modifying detector logic.

## Evaluation & Results

<!-- TODO: Add side-by-side input image, binary skin mask, and extracted skin output sample -->

## Tech Stack & Reproducibility

- `opencv-python>=4.8.0`, `numpy>=1.26.0`

```bash
git clone https://github.com/AlirezasDev/human-skin-detection.git
cd human-skin-detection
pip install -r requirements.txt

# Single image
python main.py photo.jpg results/

# Batch directory processing
python main.py --batch ./images results/

# Programmatic API examples
python example_usage.py
```

## Project Structure

```text
human-skin-detection/
├── main.py            # CLI entry point (single image & --batch modes)
├── skin_detector.py   # High-level SkinDetector orchestrator
├── detectors.py       # RGB, HSV, and YCbCr threshold implementations
├── processing.py      # Morphological filtering and mask extraction
├── config.py          # Dataclass threshold configurations
├── utils.py           # Image I/O and path helpers
├── example_usage.py   # Library usage examples
└── requirements.txt
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
