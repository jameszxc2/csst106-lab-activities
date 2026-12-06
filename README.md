# CSST106 — Laboratory Exercise No. 1: Image Manipulation

**Course:** CSST106 — Perception and Computer Vision  
**Topic:** Introduction to Computer Vision & Basic Image Manipulation using OpenCV

## Overview
This repository contains the Python/OpenCV implementation for **Laboratory Exercise No. 1**:

1. **Understanding Digital Images (Part 1)**
   - Load and display a color image (`cv2.imread`, `cv2.imshow`)
   - Inspect image dimensions (`height`, `width`, `channels`) and OpenCV's `BGR` channel ordering
   - Convert the color image to grayscale (`cv2.cvtColor`)
   - Inspect and modify pixel values at specific `(y, x)` coordinates
2. **Basic Image Operations (Part 2)**
   - Crop a Region of Interest (ROI) using NumPy slicing
   - Resize the image to smaller (50%) and larger (150%) dimensions (`cv2.resize`)
   - Rotate the image by 90 degrees clockwise (`cv2.rotate`)

## Project Structure
- `create_sample_image.py` — Generates `sample_image.png` (`600x400` BGR image)
- `lab1_image_manipulation.py` — Main OpenCV lab script executing all Part 1 & Part 2 steps
- `sample_image.png` — Sample input color image
- `outputs/` — Generated output images for original, grayscale, pixel-modified, cropped ROI, resized, and rotated steps

## Setup & Usage
```bash
pip install opencv-python
python create_sample_image.py
python lab1_image_manipulation.py
```

Pass `--no-show` to save output images without opening interactive `cv2.imshow` windows, or `--input <path>` to use a custom image.

