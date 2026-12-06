"""
CSST106 - Computer Vision and Perception
Laboratory Exercise No. 4: SURF Feature Detection (with SIFT & ORB Comparison)

Implements:
  - Activity Steps:
      1. Load grayscale image
      2. Attempt SURF detector (cv2.xfeatures2d.SURF_create) with Hessian threshold = 400
         and fall back cleanly to ORB/SIFT when patented non-free SURF is unavailable
      3. Draw rich keypoints (size + orientation) and display/save outputs
  - Extended Lab Activity Tasks:
      - Feature matching between sample_image.jpg and sample_query.jpg
      - Quantitative comparison across SURF (if available), SIFT, and ORB
      - U-SURF (upright=True) / orientation-invariance demonstration
      - Threshold sensitivity check showing how higher thresholds yield fewer keypoints
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
import cv2
import numpy as np


@dataclass
class DetectorResult:
    """Stores keypoint detection, descriptor, timing, and matching metrics."""

    name: str
    keypoints: tuple
    descriptors: np.ndarray | None
    elapsed_ms: float
    good_matches: int


def try_create_surf(hessian_threshold: int = 400, upright: bool = False):
    """Return a SURF detector if xfeatures2d & non-free algorithms are enabled, else None."""
    xfeatures2d = getattr(cv2, "xfeatures2d", None)
    if xfeatures2d is None or not hasattr(xfeatures2d, "SURF_create"):
        return None
    try:
        detector = xfeatures2d.SURF_create(hessianThreshold=hessian_threshold, upright=upright)
        # Trigger a tiny 32x32 detect call to verify non-free isn't disabled at runtime
        detector.detect(np.zeros((32, 32), dtype=np.uint8), None)
        return detector
    except cv2.error:
        return None


def match_descriptors(
    desc1: np.ndarray | None,
    desc2: np.ndarray | None,
    is_binary: bool,
    ratio_thresh: float = 0.75,
) -> list:
    """Match two descriptor sets using BFMatcher with Lowe's ratio test (or crossCheck)."""
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []

    norm = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn_matches = matcher.knnMatch(desc1, desc2, k=2)

    good = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)
    return sorted(good, key=lambda m: m.distance)


def run_detector(
    name: str,
    detector,
    img1: np.ndarray,
    img2: np.ndarray,
    is_binary: bool,
) -> tuple[DetectorResult, list, tuple]:
    """Detect keypoints/descriptors on img1 & img2, time img1, and compute good matches."""
    # Warm up OpenCV internal thread/buffer pools before timing
    detector.detectAndCompute(img1[:64, :64], None)

    t0 = time.perf_counter()
    kp1, desc1 = detector.detectAndCompute(img1, None)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    kp2, desc2 = detector.detectAndCompute(img2, None)
    good = match_descriptors(desc1, desc2, is_binary=is_binary)

    result = DetectorResult(
        name=name,
        keypoints=kp1,
        descriptors=desc1,
        elapsed_ms=elapsed_ms,
        good_matches=len(good),
    )
    return result, good, kp2


def show_or_save(
    title: str,
    image: np.ndarray,
    output_path: Path,
    show_windows: bool,
) -> None:
    """Save visualization to disk and optionally display via cv2.imshow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    print(f"  Saved: {output_path}")
    if show_windows:
        cv2.imshow(title, image)
        cv2.waitKey(0)
        cv2.destroyWindow(title)


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CSST106 Lab 4: SURF, SIFT, and ORB Features")
    parser.add_argument("--input", type=Path, default=lab_dir / "sample_image.jpg")
    parser.add_argument("--query", type=Path, default=lab_dir / "sample_query.jpg")
    parser.add_argument("--output-dir", type=Path, default=lab_dir / "outputs")
    parser.add_argument("--hessian-threshold", type=int, default=400)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    show_windows = not args.no_show

    img = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Error loading image: {args.input}")

    query = cv2.imread(str(args.query), cv2.IMREAD_GRAYSCALE)
    if query is None:
        raise FileNotFoundError(f"Error loading query image: {args.query}")

    print("=" * 66)
    print(f"CSST106 LAB 4 — FEATURE DETECTION & MATCHING (OpenCV {cv2.__version__})")
    print("=" * 66)
    print(f"Base image  : {args.input} (shape={img.shape})")
    print(f"Query image : {args.query} (shape={query.shape})")

    detectors: list[tuple[str, object, bool, str]] = []

    surf = try_create_surf(hessian_threshold=args.hessian_threshold, upright=False)
    usurf = try_create_surf(hessian_threshold=args.hessian_threshold, upright=True)
    if surf is not None:
        detectors.append((f"SURF (thresh={args.hessian_threshold})", surf, False, "surf"))
        if usurf is not None:
            detectors.append((f"U-SURF (upright=True)", usurf, False, "usurf"))
    else:
        print(
            "\n[Note] cv2.xfeatures2d.SURF_create is unavailable in this OpenCV build "
            "(patented non-free algorithm).\n"
            "       Per Lab 4 Notes, using free built-in SIFT and ORB detectors.\n"
        )

    sift = cv2.SIFT_create()
    orb = cv2.ORB_create(nfeatures=200, fastThreshold=30)
    detectors.append(("SIFT", sift, False, "sift"))
    detectors.append(("ORB", orb, True, "orb"))

    results: list[DetectorResult] = []
    for name, detector, is_binary, slug in detectors:
        res, good, kp2 = run_detector(name, detector, img, query, is_binary)
        results.append(res)

        desc_shape = res.descriptors.shape if res.descriptors is not None else None
        print(
            f"[{name}] keypoints={len(res.keypoints)}, "
            f"descriptors={desc_shape}, time={res.elapsed_ms:.2f} ms, "
            f"good_matches={res.good_matches}"
        )

        # Draw rich keypoints (size and orientation)
        kp_vis = cv2.drawKeypoints(
            img,
            res.keypoints,
            None,
            (255, 0, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        show_or_save(
            f"{name} Keypoints",
            kp_vis,
            args.output_dir / f"01_{slug}_keypoints.png",
            show_windows,
        )

        # Draw top 30 feature matches between base and rotated/scaled query image
        match_vis = cv2.drawMatches(
            img,
            res.keypoints,
            query,
            kp2,
            good[:30],
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        show_or_save(
            f"{name} Feature Matches (Top 30)",
            match_vis,
            args.output_dir / f"02_{slug}_matches.png",
            show_windows,
        )

    # Threshold sensitivity check (demonstrates Question 1: higher threshold -> fewer keypoints)
    print("\nThreshold Sensitivity Check:")
    if surf is not None:
        for thresh in (100, 400, 1000, 2000):
            d = try_create_surf(hessian_threshold=thresh)
            kps = d.detect(img, None)
            print(f"  SURF hessianThreshold={thresh:4d} -> {len(kps)} keypoints")
    else:
        for contrast_thresh in (0.02, 0.04, 0.08, 0.12):
            d = cv2.SIFT_create(contrastThreshold=contrast_thresh)
            kps = d.detect(img, None)
            print(f"  SIFT contrastThreshold={contrast_thresh:.2f} -> {len(kps)} keypoints")
        for fast_thresh in (15, 30, 50, 80):
            d = cv2.ORB_create(nfeatures=5000, fastThreshold=fast_thresh)
            kps = d.detect(img, None)
            print(f"  ORB  fastThreshold={fast_thresh:2d}      -> {len(kps)} keypoints")

    if show_windows:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
