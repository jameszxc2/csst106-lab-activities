# Laboratory Exercise No. 3: Histogram Equalization and Contrast Adjustment

**Course:** CSST106 — Perception and Computer Vision  
**Topic:** Histogram Equalization and Contrast Adjustment in Computer Vision  
**Week No.:** 4–5

## Objective
- Understand and implement histogram equalization to enhance image contrast.
- Perform global and adaptive histogram equalization (CLAHE) to improve image quality.
- Apply contrast adjustment techniques and analyze their impact on image visualization and histograms.

## Files
- `create_sample_image.py` — Generates `sample_low_contrast.png` (`640x420` color image with a compressed intensity range)
- `lab3_histogram_equalization.py` — Implements Part 1 (grayscale & color YUV histogram equalization) and Part 2 (linear contrast stretching & CLAHE) with histogram plots
- `sample_low_contrast.png` — Low-contrast input color image
- `outputs/`
  - `01_original_gray.png` — Grayscale input (`420x640`)
  - `02_gray_equalized.png` — Globally equalized grayscale (`cv2.equalizeHist`)
  - `03_color_equalized_yuv.png` — Color image equalized on the `Y` (luminance) channel in YUV space
  - `04_linear_stretched.png` — Linear min-max contrast-stretched grayscale image
  - `05_clahe_equalized.png` — CLAHE output (`clipLimit=2.0, tileGridSize=(8, 8)`)
  - `06_part1_histogram_equalization.png` — Part 1 side-by-side images and histograms
  - `07_part2_contrast_and_clahe.png` — Part 2 side-by-side comparison and histograms

## Usage
```bash
pip install opencv-python matplotlib
python create_sample_image.py
python lab3_histogram_equalization.py
```

Pass `--no-show` to save output images without opening matplotlib windows, or `--input <path>` to test a custom image.

---

## Part 4: Observations
1. **Visibility of Details & Overall Contrast:**
   - The original grayscale image has a narrow intensity distribution (`[71, 149]`, `std = 14.18`), making details such as the house windows, text, and ground grid look washed out.
   - **Linear contrast stretching** spreads the range across `[0, 255]` (`std = 46.34`) while preserving relative tonal proportions.
   - **Global histogram equalization** (`cv2.equalizeHist`) maximizes overall contrast (`[0, 255]`, `std = 73.15`), making dark and bright features stand out strongly; equalizing only the `Y` channel in YUV preserves natural color hues while boosting brightness contrast.
2. **Standard Histogram Equalization vs. CLAHE:**
   - **Standard global equalization** applies a single mapping to the whole image, which pushes the sky very bright and the ground very dark.
   - **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) operates locally on small tiles (`[59, 173]`, `std = 17.05`), improving local edge contrast (windows, grid lines, text) without washing out bright areas or crushing dark regions.
3. **Amplification of Noise or Artifacts:**
   - **Global equalization** noticeably amplifies subtle sensor grain in smooth regions (sky and grass) and produces discrete gaps ("comb" spikes) in the histogram because quantized bins are spread apart.
   - **CLAHE** limits noise amplification via its `clipLimit`, though very faint local brightness transitions (subtle haloing) can appear near tile borders around high-contrast edges.

---

## Questions & Answers

1. **What is histogram equalization?**  
   Histogram equalization is an image enhancement technique that redistributes pixel intensity values across the full available dynamic range (`0`–`255` for 8-bit images) so the output histogram is more uniform, increasing image contrast.

2. **Why do we need histogram equalization?**  
   Captured images often suffer from poor lighting, underexposure, or overexposure, squeezing pixel intensities into a narrow range and hiding fine details. Histogram equalization improves visual clarity and helps downstream computer vision algorithms (such as edge detection, feature extraction, and object recognition) distinguish structures reliably.

3. **How does histogram equalization work?**  
   It computes the image's intensity histogram, normalizes it into a probability distribution, calculates the **Cumulative Distribution Function (CDF)**, and uses the scaled CDF as a lookup table to remap each pixel's original intensity to a new value across `[0, 255]`.

4. **How does CLAHE work?**  
   **Contrast Limited Adaptive Histogram Equalization (CLAHE)** divides the image into small non-overlapping tiles (e.g., `8x8`), clips each tile's histogram at a specified `clipLimit` (redistributing excess counts evenly to prevent noise over-amplification), equalizes each tile independently, and uses bilinear interpolation across neighboring tiles to eliminate visible seams.

5. **What is the possible real-world application for histogram equalization?**  
   - **Medical Imaging:** Enhancing X-rays, CT scans, and MRI images to make subtle tissue or bone structures clearer.
   - **Surveillance & Autonomous Driving:** Improving visibility in low-light, foggy, or high-glare camera feeds.
   - **Satellite & Aerial Imagery:** Enhancing terrain and infrastructure details across varying illumination conditions.

---

## Conclusion
In this laboratory exercise, global histogram equalization (`cv2.equalizeHist` for grayscale and YUV luminance equalization for color images), linear contrast stretching, and CLAHE (`cv2.createCLAHE`) were implemented and compared alongside their intensity histograms. Global equalization produces the strongest overall contrast spread but can over-amplify noise in flat regions and over-darken/over-brighten large areas. By contrast, linear stretching preserves global tonal balance, and CLAHE adapts to local regions with contrast limiting—making CLAHE particularly effective for revealing fine local details while keeping noise under control.
