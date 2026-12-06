"""
CSST106 - Perception and Computer Vision
Laboratory Exercise No. 3: Histogram Equalization and Contrast Adjustment

Covers:
  Part 1: Histogram Equalization
    - Load color/grayscale image, convert to grayscale if needed
    - Compute histogram (cv2.calcHist)
    - Apply grayscale equalization (cv2.equalizeHist)
    - Apply color equalization on luminance (Y) channel in YUV space
    - Display original & equalized images with histograms before/after
  Part 2: Contrast Adjustment
    - Linear contrast adjustment (min-max contrast stretching)
    - Adaptive Histogram Equalization (CLAHE via cv2.createCLAHE)
    - Visualize Original, Global Equalized, Contrast Stretched, and CLAHE with histograms
"""

import argparse
from pathlib import Path
import cv2
import matplotlib
import numpy as np


def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """Compute 256-bin intensity histogram for a uint8 grayscale image."""
    return cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()


def linear_contrast_stretch(gray: np.ndarray) -> np.ndarray:
    """Apply linear min-max contrast stretching across [0, 255]."""
    min_val = float(gray.min())
    max_val = float(gray.max())
    if max_val <= min_val:
        return gray.copy()
    stretched = (gray.astype(np.float32) - min_val) * (255.0 / (max_val - min_val))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def equalize_color_yuv(bgr_img: np.ndarray) -> np.ndarray:
    """Equalize luminance (Y) channel in YUV color space and convert back to BGR."""
    yuv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def save_comparison_grid(
    panels: list[tuple[str, np.ndarray, np.ndarray | None]],
    output_path: Path,
    suptitle: str,
    show_plot: bool,
) -> None:
    """Plot images (top row) and their histograms (bottom row) side by side."""
    import matplotlib.pyplot as plt

    cols = len(panels)
    fig, axes = plt.subplots(2, cols, figsize=(4.5 * cols, 7))
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")

    for col_idx, (title, img, hist) in enumerate(panels):
        ax_img = axes[0, col_idx]
        if img.ndim == 2:
            ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax_img.set_title(title, fontsize=10)
        ax_img.axis("off")

        ax_hist = axes[1, col_idx]
        if hist is None:
            # For color images, plot luminance histogram
            lum = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)[:, :, 0]
            hist = compute_histogram(lum)
            ax_hist.set_title("Luminance (Y) Histogram", fontsize=9)
        else:
            ax_hist.set_title("Intensity Histogram", fontsize=9)
        ax_hist.plot(hist, color="#1f77b4", linewidth=1.2)
        ax_hist.fill_between(range(256), hist, color="#1f77b4", alpha=0.25)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Pixel Intensity")
        ax_hist.set_ylabel("Pixel Count")
        ax_hist.grid(alpha=0.25)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def run_lab3(image_path: Path, output_dir: Path, show_plot: bool = True) -> None:
    """Run Part 1 (Histogram Equalization) and Part 2 (Contrast Adjustment)."""
    if not show_plot:
        matplotlib.use("Agg")

    color_img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if color_img is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")

    gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

    # Part 1: Histogram Equalization (Grayscale & Color YUV)
    gray_eq = cv2.equalizeHist(gray)
    color_eq = equalize_color_yuv(color_img)

    # Part 2: Linear Contrast Stretching & Adaptive Histogram Equalization (CLAHE)
    gray_stretched = linear_contrast_stretch(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "01_original_gray.png"), gray)
    cv2.imwrite(str(output_dir / "02_gray_equalized.png"), gray_eq)
    cv2.imwrite(str(output_dir / "03_color_equalized_yuv.png"), color_eq)
    cv2.imwrite(str(output_dir / "04_linear_stretched.png"), gray_stretched)
    cv2.imwrite(str(output_dir / "05_clahe_equalized.png"), gray_clahe)

    # Save side-by-side figures with histograms
    save_comparison_grid(
        panels=[
            ("Original Grayscale", gray, compute_histogram(gray)),
            ("Equalized Grayscale", gray_eq, compute_histogram(gray_eq)),
            ("Original Color", color_img, None),
            ("Color Equalized (YUV Y)", color_eq, None),
        ],
        output_path=output_dir / "06_part1_histogram_equalization.png",
        suptitle="Part 1: Global Histogram Equalization (Grayscale & Color Luminance)",
        show_plot=show_plot,
    )

    save_comparison_grid(
        panels=[
            ("Original Grayscale", gray, compute_histogram(gray)),
            ("Linear Contrast Stretch", gray_stretched, compute_histogram(gray_stretched)),
            ("Global EqualizeHist", gray_eq, compute_histogram(gray_eq)),
            ("CLAHE (clip=2.0, 8x8)", gray_clahe, compute_histogram(gray_clahe)),
        ],
        output_path=output_dir / "07_part2_contrast_and_clahe.png",
        suptitle="Part 2: Contrast Adjustment — Linear Stretch vs. Global Eq vs. CLAHE",
        show_plot=show_plot,
    )

    print(f"Input image           : {image_path} (shape={color_img.shape})")
    print(f"Original gray range   : [{int(gray.min())}, {int(gray.max())}], std={gray.std():.2f}")
    print(f"Linear stretched range: [{int(gray_stretched.min())}, {int(gray_stretched.max())}], std={gray_stretched.std():.2f}")
    print(f"Global equalized range: [{int(gray_eq.min())}, {int(gray_eq.max())}], std={gray_eq.std():.2f}")
    print(f"CLAHE equalized range : [{int(gray_clahe.min())}, {int(gray_clahe.max())}], std={gray_clahe.std():.2f}")
    print(f"Saved all outputs to  : {output_dir}")


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="CSST106 Lab 3: Histogram Equalization and Contrast Adjustment"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=lab_dir / "sample_low_contrast.png",
        help="Path to the input image (default: lab3/sample_low_contrast.png)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=lab_dir / "outputs",
        help="Directory to save output images (default: lab3/outputs/)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save outputs without opening matplotlib windows",
    )
    args = parser.parse_args()

    run_lab3(args.input, args.output_dir, show_plot=not args.no_show)


if __name__ == "__main__":
    main()

