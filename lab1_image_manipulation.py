"""
CSST106 - Perception and Computer Vision
Laboratory Exercise No. 1: Image Manipulation

Covers:
  Part 1: Understanding Digital Images
    - Load and display a color image (cv2.imread, cv2.imshow)
    - Print shape, identify height/width/channels, and explain BGR ordering
    - Convert to grayscale and display
    - Examine and modify pixel values at specific coordinates
  Part 2: Basic Image Operations
    - Crop a Region of Interest (ROI)
    - Resize to smaller and larger dimensions
    - Rotate the image by 90 degrees
"""

import argparse
from pathlib import Path
import cv2
import numpy as np


def show_and_save(
    title: str,
    image: np.ndarray,
    output_path: Path,
    show_windows: bool,
) -> None:
    """Save an image to disk and optionally display it with cv2.imshow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    print(f"  Saved: {output_path}")

    if show_windows:
        cv2.imshow(title, image)
        print(f"  Displaying '{title}' (press any key in the image window to continue)...")
        cv2.waitKey(0)
        cv2.destroyWindow(title)


def part1_load_and_explore(
    image_path: Path,
    output_dir: Path,
    show_windows: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Load color image, inspect dimensions/BGR order, and convert to grayscale."""
    print("=" * 60)
    print("PART 1 - STEP 2: LOAD AND EXPLORE AN IMAGE")
    print("=" * 60)

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")

    print(f"Loaded image: {image_path}")
    print(f"Image shape (img.shape): {img.shape}")

    height, width, channels = img.shape
    print(f"  Height   : {height} pixels (rows)")
    print(f"  Width    : {width} pixels (columns)")
    print(f"  Channels : {channels} (color channels)")
    print(
        "  Color Ordering: OpenCV uses BGR (Blue, Green, Red) order instead of RGB.\n"
        "  For each pixel [B, G, R], index 0 is Blue, index 1 is Green, and index 2 is Red,\n"
        "  with intensities ranging from 0 (darkest) to 255 (brightest)."
    )

    show_and_save("1. Original Color Image (BGR)", img, output_dir / "01_original.png", show_windows)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"\nGrayscale image shape (gray.shape): {gray.shape} (2D: height x width, 1 intensity value per pixel)")
    show_and_save("2. Grayscale Image", gray, output_dir / "02_grayscale.png", show_windows)

    return img, gray


def part1_explore_pixels(
    img: np.ndarray,
    gray: np.ndarray,
    output_dir: Path,
    show_windows: bool,
) -> np.ndarray:
    """Inspect pixel values at specific coordinates and modify pixel colors."""
    print("\n" + "=" * 60)
    print("PART 1 - STEP 3: EXPLORE IMAGE PROPERTIES (PIXEL VALUES)")
    print("=" * 60)

    height, width = img.shape[:2]
    sample_coords = [
        ("Top-left Blue block", (70, 70)),
        ("Top Green block", (70, 170)),
        ("Top Red block", (70, 270)),
        ("Image center", (height // 2, width // 2)),
    ]

    for label, (y, x) in sample_coords:
        if 0 <= y < height and 0 <= x < width:
            bgr = img[y, x]
            gray_val = gray[y, x]
            print(f"  {label:22s} at (y={y:3d}, x={x:3d}) -> BGR={bgr.tolist()}, Grayscale={int(gray_val)}")

    # Modify a single pixel and a small visible patch so the change is easy to observe
    modified = img.copy()
    target_y, target_x = min(70, height - 1), min(70, width - 1)
    before_bgr = modified[target_y, target_x].copy()
    new_bgr = np.array([0, 255, 255], dtype=np.uint8)  # Bright Yellow in BGR

    modified[target_y, target_x] = new_bgr
    print(
        f"\nSingle-pixel modification at (y={target_y}, x={target_x}): "
        f"before BGR={before_bgr.tolist()} -> after BGR={modified[target_y, target_x].tolist()}"
    )

    # Also change a 20x20 pixel block inside the blue region so it stands out visually in screenshots
    y1, y2 = max(0, target_y - 10), min(height, target_y + 10)
    x1, x2 = max(0, target_x - 10), min(width, target_x + 10)
    modified[y1:y2, x1:x2] = new_bgr
    print(f"Applied visible 20x20 yellow patch at y=[{y1}:{y2}], x=[{x1}:{x2}] for visual inspection.")

    show_and_save(
        "3. Pixel Modified Image",
        modified,
        output_dir / "03_pixel_modified.png",
        show_windows,
    )
    return modified


def part2_manipulate_image(
    img: np.ndarray,
    output_dir: Path,
    show_windows: bool,
) -> None:
    """Perform cropping (ROI), resizing (smaller & larger), and 90-degree rotation."""
    print("\n" + "=" * 60)
    print("PART 2 - STEP 4: BASIC IMAGE OPERATIONS")
    print("=" * 60)

    height, width = img.shape[:2]

    # 1. Crop a Region of Interest (ROI) centered around the upper-right object
    y1, y2 = int(height * 0.10), int(height * 0.48)
    x1, x2 = int(width * 0.68), int(width * 0.93)
    roi = img[y1:y2, x1:x2]
    print(f"1. Cropped ROI y=[{y1}:{y2}], x=[{x1}:{x2}] -> shape: {roi.shape}")
    show_and_save("4. Cropped ROI", roi, output_dir / "04_cropped_roi.png", show_windows)

    # 2. Resize to smaller (50%) and larger (150%) dimensions
    smaller_dims = (max(1, width // 2), max(1, height // 2))
    resized_small = cv2.resize(img, smaller_dims, interpolation=cv2.INTER_AREA)
    print(f"2a. Resized smaller (50%) -> width x height = {smaller_dims}, shape: {resized_small.shape}")
    show_and_save(
        "5. Resized Smaller (50%)",
        resized_small,
        output_dir / "05_resized_smaller.png",
        show_windows,
    )

    larger_dims = (int(width * 1.5), int(height * 1.5))
    resized_large = cv2.resize(img, larger_dims, interpolation=cv2.INTER_CUBIC)
    print(f"2b. Resized larger (150%) -> width x height = {larger_dims}, shape: {resized_large.shape}")
    show_and_save(
        "6. Resized Larger (150%)",
        resized_large,
        output_dir / "06_resized_larger.png",
        show_windows,
    )

    # 3. Rotate the image by 90 degrees clockwise
    rotated_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    print(f"3. Rotated 90 degrees clockwise -> shape: {rotated_90.shape}")
    show_and_save(
        "7. Rotated 90 Degrees",
        rotated_90,
        output_dir / "07_rotated_90.png",
        show_windows,
    )


def main() -> None:
    workspace_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CSST106 Lab 1: Image Manipulation with OpenCV")
    parser.add_argument(
        "--input",
        type=Path,
        default=workspace_dir / "sample_image.png",
        help="Path to the input color image (default: sample_image.png)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_dir / "outputs",
        help="Directory to save processed images (default: outputs/)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save output images without opening cv2.imshow GUI windows",
    )
    args = parser.parse_args()

    show_windows = not args.no_show
    img, gray = part1_load_and_explore(args.input, args.output_dir, show_windows)
    part1_explore_pixels(img, gray, args.output_dir, show_windows)
    part2_manipulate_image(img, args.output_dir, show_windows)

    if show_windows:
        cv2.destroyAllWindows()

    print("\nAll Laboratory Exercise No. 1 operations completed successfully!")


if __name__ == "__main__":
    main()
