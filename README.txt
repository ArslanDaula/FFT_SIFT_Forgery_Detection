
FFT-SIFT Copy-Move Forgery Detection (minimal implementation)
============================================================

Files included:
- fft_sift.py       : Main module implementing FFT high-pass + SIFT feature extraction, matching, DBSCAN clustering and RANSAC verification.
- run_pipeline.py   : Example script to run the pipeline on a single image and save outputs (filtered image, mask, overlay).
- config.json       : Default hyperparameters used by the pipeline.
- README.txt        : This file.

Requirements:
- Python 3.8+
- numpy
- opencv-python (recommended: opencv-contrib-python to get SIFT)
- scikit-learn
- matplotlib (for visualization in run_pipeline.py)

Installation (example):
pip install numpy opencv-contrib-python scikit-learn matplotlib

Usage examples:
1) Run pipeline on one image and save outputs:
   python run_pipeline.py --image path/to/image.jpg --out out_dir

Notes:
- This implementation is a minimal, research-oriented reproducible codebase to accompany the manuscript.
- If your OpenCV build does not support SIFT, the code will fall back to ORB with a warning (results will differ).
- The pipeline is optimized for clarity and reproducibility rather than maximum speed.

Configuration:
- Edit config.json to change FFT cut-off frequency (D0), Butterworth order, DBSCAN eps/minPts, RANSAC thresholds, etc.
