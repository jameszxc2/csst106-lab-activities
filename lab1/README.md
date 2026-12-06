# Laboratory Exercise No. 1: Image Manipulation

**Course:** CSST106 — Perception and Computer Vision  
**Topic:** Introduction to Computer Vision & Basic Image Manipulation using OpenCV

## Steps Covered
1. **Part 1 — Understanding Digital Images**
   - Load and display a color image (`cv2.imread`, `cv2.imshow`)
   - Print `img.shape` (`height`, `width`, `channels`) and explain OpenCV's `BGR` channel ordering
   - Convert to grayscale (`cv2.cvtColor`) and display
   - Inspect and modify pixel values at specific `(y, x)` coordinates
2. **Part 2 — Basic Image Operations**
   - Crop a Region of Interest (ROI) using NumPy slicing
   - Resize the image to smaller (50%) and larger (150%) dimensions (`cv2.resize`)
   - Rotate the image by 90 degrees clockwise (`cv2.rotate`)

## Files
- `create_sample_image.py` — Generates `sample_image.png` (`600x400` BGR image)
- `lab1_image_manipulation.py` — Main OpenCV script executing all Part 1 & Part 2 steps
- `sample_image.png` — Sample input color image
- `outputs/` — Saved output images (`01_original.png` through `07_rotated_90.png`)

## Usage
```bash
python create_sample_image.py
python lab1_image_manipulation.py
```

Pass `--no-show` to save output images without opening interactive `cv2.imshow` windows, or `--input <path>` to use a custom image.
