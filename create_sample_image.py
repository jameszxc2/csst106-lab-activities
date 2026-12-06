"""Generate a colorful sample image for CSST106 Laboratory Exercise No. 1."""

from pathlib import Path
import cv2
import numpy as np


def create_sample_image(output_path: Path, width: int = 600, height: int = 400) -> Path:
    """Create a synthetic BGR color image with distinct shapes, colors, and text."""
    # Start with a soft vertical sky-like gradient (BGR)
    y_coords = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    blue = (235 - 75 * y_coords).astype(np.uint8)
    green = (210 - 50 * y_coords).astype(np.uint8)
    red = (180 - 40 * y_coords).astype(np.uint8)
    image = np.repeat(np.dstack([blue, green, red]), width, axis=1)

    # Green ground band at the bottom
    cv2.rectangle(image, (0, 300), (width, height), (70, 160, 60), thickness=-1)

    # Pure-color reference blocks (top-left) for easy BGR pixel inspection
    cv2.rectangle(image, (30, 30), (110, 110), (255, 0, 0), thickness=-1)    # Blue
    cv2.rectangle(image, (130, 30), (210, 110), (0, 255, 0), thickness=-1)   # Green
    cv2.rectangle(image, (230, 30), (310, 110), (0, 0, 255), thickness=-1)   # Red

    # Yellow sun/circle on the upper-right (good ROI target)
    cv2.circle(image, (480, 110), 55, (0, 220, 255), thickness=-1)
    cv2.circle(image, (480, 110), 55, (0, 140, 200), thickness=3)

    # Central house-like shape (magenta body + dark blue roof)
    cv2.rectangle(image, (200, 175), (380, 300), (180, 80, 200), thickness=-1)
    roof = np.array([[185, 175], [290, 105], [395, 175]], dtype=np.int32)
    cv2.fillPoly(image, [roof], (140, 60, 30))
    cv2.rectangle(image, (270, 225), (315, 300), (60, 40, 30), thickness=-1)

    # Crisp label
    cv2.putText(
        image,
        "CSST106 - Lab 1",
        (25, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return output_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "sample_image.png"
    saved = create_sample_image(target)
    print(f"Created sample image at: {saved}")

