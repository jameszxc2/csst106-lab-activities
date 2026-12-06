# Laboratory Exercise No. 4: SURF Feature Detection in Python using OpenCV

**Course:** CSST106 — Computer Vision and Perception  
**Topic:** SURF Feature Detection in Python using OpenCV  
**Week No.:** 6

## Objective
To understand and implement **SURF (Speeded-Up Robust Features)** feature detection on images using OpenCV in Python—learning how keypoints and descriptors are detected, matched, and visualized, and how SURF compares with **SIFT** and **ORB**.

## OpenCV Build Note
OpenCV `5.1.0` excludes patented non-free algorithms (`cv2.xfeatures2d.SURF_create` is not present in standard PyPI OpenCV builds unless compiled from source with `OPENCV_ENABLE_NONFREE=ON`). Following the **Lab 4 Notes**, `lab4_surf_features.py` automatically attempts `cv2.xfeatures2d.SURF_create(hessianThreshold=400)` (and `U-SURF` with `upright=True`) and falls back cleanly to the built-in free **SIFT** (`cv2.SIFT_create`) and **ORB** (`cv2.ORB_create`) detectors for keypoint visualization, feature matching, and quantitative comparison.

## Files
- `create_sample_images.py` — Generates `sample_image.jpg` (`640x440`) and a rotated/scaled `sample_query.jpg` (`22°`, `0.85x` scale)
- `lab4_surf_features.py` — Runs keypoint detection (`DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS`), `BFMatcher` ratio-test matching (`sample_image.jpg` vs `sample_query.jpg`), detector comparison, and threshold sensitivity testing
- `sample_image.jpg`, `sample_query.jpg` — Sample test and transformed query images
- `outputs/`
  - `01_sift_keypoints.png`, `02_sift_matches.png`
  - `01_orb_keypoints.png`, `02_orb_matches.png`

## Observed Run Summary (`OpenCV 5.1.0`)
| Detector | Keypoints (`sample_image.jpg`) | Descriptor Shape | Detection Time | Good Matches (`sample_query.jpg`) |
| :--- | :---: | :---: | :---: | :---: |
| SIFT (`cv2.SIFT_create`) | `554` | `(554, 128)` (`float32`) | `75.88 ms` | `188` |
| ORB (`nfeatures=200, fastThreshold=30`) | `200` | `(200, 32)` (`uint8` binary) | `653.87 ms` | `71` |

*(Note: In this OpenCV 5.1.0 CPU run on `440x640`, SIFT executed faster than ORB; in typical multi-scale real-time pipelines with `FAST`+`BRIEF`, ORB's 32-byte binary Hamming matching is lightweight and memory-efficient.)*

## Usage
```bash
python create_sample_images.py
python lab4_surf_features.py
```

Pass `--no-show` to save output images without opening `cv2.imshow` windows.

---

## Questions for Students (Answers)

1. **What effect does changing the Hessian threshold have on the number of detected keypoints?**  
   Increasing the Hessian threshold makes the detector stricter by filtering out weak blob/corner responses, which **reduces the number of detected keypoints** (leaving only the strongest, most salient features). Lowering the threshold detects **more keypoints**, including finer or noisier local details. This same trend is observed in our threshold sensitivity run (`SIFT contrastThreshold` `0.02 → 0.12`: `556 → 546` keypoints; `ORB fastThreshold` `15 → 80`: `2400 → 1006` keypoints).

2. **What are the descriptors in SURF used for, and why are they important?**  
   SURF descriptors (typically 64- or 128-element vectors computed from Haar wavelet responses around each keypoint's neighborhood) encode the **local appearance, scale, and orientation** of each keypoint numerically. They are important because they allow two images—even under rotation, scaling, or brightness changes—to be **matched reliably** for tasks like image stitching, object recognition, panorama alignment, and camera pose estimation.

3. **How does SURF compare to SIFT and ORB in feature detection and speed?**  
   - **SURF vs. SIFT:** SURF approximates SIFT's Difference-of-Gaussians (DoG) detector using box filters on **integral images** and Haar wavelets instead of 128-D gradient histograms, making SURF faster than classical SIFT while remaining scale- and rotation-invariant (and even faster in **U-SURF** `upright=True` mode when rotation invariance is unnecessary). However, SURF remains patented, whereas SIFT is now patent-free and included in standard OpenCV.
   - **SURF vs. ORB:** **ORB** combines a FAST corner detector with a rotated binary BRIEF descriptor (`32` bytes / `256` bits matched via fast Hamming distance), making ORB completely **patent-free** and very memory-efficient for real-time/embedded applications, though SURF and SIFT generally provide stronger scale-space invariance and descriptor distinctiveness across larger viewpoint/scale changes.
