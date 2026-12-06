# Laboratory Activity 2: Edge Detection Technique

**Course:** CSST106 — Perception and Computer Vision  
**Topic:** Edge Detection Technique (Sobel & Canny)

## Objective
To understand and implement fundamental edge detection algorithms using Python and OpenCV—specifically the **Sobel** and **Canny** edge detectors—by preprocessing images with grayscale conversion and Gaussian blur, extracting edges, and comparing the resulting edge maps side by side.

## Files
- `create_sample_input.py` — Generates `input.jpg` (`640x420` scene with sharp edges, curves, grid patterns, and subtle texture)
- `lab2_edge_detection.py` — Implements grayscale loading, Gaussian blur (`3x3`), Sobel (`ksize=3`, `CV_64F` magnitude), and Canny (`thresholds=(100, 200)`), displaying and saving side-by-side results
- `input.jpg` — Sample input image
- `outputs/`
  - `01_original_gray.png` — Grayscale input image (`420x640`)
  - `02_sobel_edges.png` — Combined Sobel gradient magnitude map
  - `03_canny_edges.png` — Binary Canny edge map
  - `04_comparison_side_by_side.png` — Side-by-side comparison (`Original Image`, `Sobel Edge Detection`, `Canny Edge Detection`)

## Usage
```bash
pip install opencv-python matplotlib
python create_sample_input.py
python lab2_edge_detection.py
```

Pass `--no-show` to save output images without opening the matplotlib window, or `--input <path>` to test a different image.

---

## Question & Answers

**1. Explain the differences between the edge maps produced by each method.**

- **Edge Representation (Continuous Gradient vs. Binary Edges):**
  - **Sobel** computes horizontal (`sobelx`) and vertical (`sobely`) intensity derivatives and combines them via `cv2.magnitude(sobelx, sobely)`. Its edge map contains **continuous gradient magnitudes** (`0.00` to `617.01` on `input.jpg`), so stronger transitions appear brighter and weaker transitions appear dimmer.
  - **Canny** produces a **strictly binary edge map** (`0` for non-edge, `255` for edge), where pixels are classified cleanly as edges or background (`4,926` edge pixels out of `268,800` on `input.jpg`).
- **Edge Thickness & Localization:**
  - **Sobel** produces **thicker, blurred edges** (several pixels wide) because it outputs raw gradient responses across transition zones without thinning.
  - **Canny** applies **non-maximum suppression**, keeping only local gradient peaks along the edge normal to produce **sharp, single-pixel-wide edges**.
- **Noise Sensitivity & Connectivity:**
  - **Sobel** preserves faint intensity variations and background noise as low-intensity gray responses because it does not perform thresholding on its own.
  - **Canny** uses **double (hysteresis) thresholding** (`100` low, `200` high): weak gradients are suppressed unless they connect to strong edges, reducing background noise while preserving continuous contours.

---

## Conclusion
In this laboratory exercise, grayscale preprocessing and Gaussian smoothing (`3x3`) prepared the image for reliable gradient computation before comparing Sobel and Canny edge detection side by side. The Sobel operator is straightforward and highlights directional gradient strength, making edge intensity easy to observe, though its edges are thicker and retain faint noise. By combining Gaussian smoothing, gradient computation, non-maximum suppression, and hysteresis thresholding, the Canny edge detector produces cleaner, thinner, and better-localized edge contours suited for downstream computer vision tasks such as object detection, segmentation, and feature extraction.
