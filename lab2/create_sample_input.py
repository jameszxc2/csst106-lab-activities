"""Generate a sample input.jpg image with rich edges and gradients for CSST106 Lab 2."""

from pathlib import Path
import cv2
import numpy as np


def create_sample_input(output_path: Path, width: int = 640, height: int = 420) -> Path:
    """Create a synthetic scene with sharp edges, curves, grids, and smooth gradients."""
    rng = np.random.default_rng(42)

    # Smooth sky gradient background
    y_grad = np.linspace(220, 120, height, dtype=np.float32)[:, None]
    bg = np.repeat(np.dstack([y_grad, y_grad * 0.92, y_grad * 0.80]), width, axis=1)
    image = np.clip(bg, 0, 255).astype(np.uint8)

    # Subtle texture noise in the background so Sobel vs Canny thresholding differs visibly
    noise = rng.normal(0, 4.0, image.shape)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Ground plane
    cv2.rectangle(image, (0, 310), (width, height), (75, 130, 80), thickness=-1)

    # House with sharp horizontal, vertical, and diagonal edges
    cv2.rectangle(image, (90, 170), (270, 310), (210, 195, 180), thickness=-1)
    cv2.rectangle(image, (90, 170), (270, 310), (60, 50, 45), thickness=2)
    roof = np.array([[70, 170], [180, 85], [290, 170]], dtype=np.int32)
    cv2.fillPoly(image, [roof], (55, 70, 145))
    cv2.rectangle(image, (160, 230), (205, 310), (45, 55, 75), thickness=-1)
    cv2.rectangle(image, (115, 200), (145, 230), (235, 225, 175), thickness=-1)
    cv2.rectangle(image, (215, 200), (245, 230), (235, 225, 175), thickness=-1)

    # Concentric circles (curved edges)
    cv2.circle(image, (485, 135), 72, (40, 175, 235), thickness=-1)
    cv2.circle(image, (485, 135), 48, (25, 110, 190), thickness=4)
    cv2.circle(image, (485, 135), 24, (245, 245, 245), thickness=3)

    # High-contrast checkerboard block (fine grid edges)
    grid_x0, grid_y0, cell = 390, 235, 22
    for row in range(4):
        for col in range(6):
            color = (30, 30, 30) if (row + col) % 2 == 0 else (235, 235, 235)
            x1, y1 = grid_x0 + col * cell, grid_y0 + row * cell
            cv2.rectangle(image, (x1, y1), (x1 + cell, y1 + cell), color, thickness=-1)

    cv2.putText(
        image,
        "CSST106 LAB 2",
        (30, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (250, 250, 250),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return output_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "input.jpg"
    saved = create_sample_input(target)
    print(f"Created sample input image at: {saved}")

