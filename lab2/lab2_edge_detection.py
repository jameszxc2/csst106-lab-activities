"""
CSST106 - Perception and Computer Vision
Laboratory Activity 2: Edge Detection Technique (Sobel & Canny)
"""

import argparse
from pathlib import Path
import cv2
import matplotlib
import numpy as np


def edge_detection(
    image_path: Path,
    output_dir: Path,
    show_plot: bool = True,
) -> None:
    """Perform Sobel and Canny edge detection and save/display side-by-side results."""
    if not show_plot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Load the image in grayscale
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Image not found or path is incorrect: {image_path}")
        return

    # Apply Gaussian blur to reduce noise
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)

    # Sobel edge detection (detects edges along x and y gradient directions)
    sobelx = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = cv2.magnitude(sobelx, sobely)

    # Canny edge detection (detects strong edges using gradient and hysteresis thresholding)
    edges_canny = cv2.Canny(img_blur, 100, 200)

    # Save individual outputs for documentation/screenshots
    output_dir.mkdir(parents=True, exist_ok=True)
    sobel_uint8 = cv2.normalize(sobel_combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    cv2.imwrite(str(output_dir / "01_original_gray.png"), img)
    cv2.imwrite(str(output_dir / "02_sobel_edges.png"), sobel_uint8)
    cv2.imwrite(str(output_dir / "03_canny_edges.png"), edges_canny)

    # Display results side by side using matplotlib
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(sobel_combined, cmap="gray")
    plt.title("Sobel Edge Detection")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(edges_canny, cmap="gray")
    plt.title("Canny Edge Detection")
    plt.axis("off")

    plt.tight_layout()
    comparison_path = output_dir / "04_comparison_side_by_side.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches="tight")

    print(f"Processed input image : {image_path} (shape={img.shape})")
    print(f"Sobel magnitude range : [{sobel_combined.min():.2f}, {sobel_combined.max():.2f}]")
    print(f"Canny edge pixels     : {int(np.count_nonzero(edges_canny))} / {edges_canny.size}")
    print(f"Saved outputs to      : {output_dir}")

    if show_plot:
        plt.show()
    else:
        plt.close()


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CSST106 Lab 2: Sobel and Canny Edge Detection")
    parser.add_argument(
        "--input",
        type=Path,
        default=lab_dir / "input.jpg",
        help="Path to the input image (default: lab2/input.jpg)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=lab_dir / "outputs",
        help="Directory to save output images (default: lab2/outputs/)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save outputs without opening the matplotlib window",
    )
    args = parser.parse_args()

    edge_detection(args.input, args.output_dir, show_plot=not args.no_show)


if __name__ == "__main__":
    main()

