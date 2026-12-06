"""Generate a low-contrast color sample image for CSST106 Lab 3."""

from pathlib import Path
import cv2
import numpy as np


def create_low_contrast_image(output_path: Path, width: int = 640, height: int = 420) -> Path:
    """Create a low-contrast scene with subtle details and compressed intensity range."""
    rng = np.random.default_rng(7)

    # Start from a rich scene, then compress its dynamic range to simulate poor contrast
    scene = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient + ground
    y_grad = np.linspace(210, 140, height, dtype=np.float32)[:, None]
    scene[:, :] = np.clip(np.dstack([y_grad, y_grad * 0.9, y_grad * 0.75]), 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (0, 290), (width, height), (55, 120, 60), thickness=-1)

    # Subtle clouds / sun with low local contrast
    cv2.circle(scene, (500, 105), 55, (140, 215, 245), thickness=-1)
    cv2.ellipse(scene, (150, 95), (75, 28), 0, 0, 360, (235, 235, 235), thickness=-1)

    # Building with subtle window/brick details and dark shadow region
    cv2.rectangle(scene, (180, 145), (390, 290), (140, 110, 165), thickness=-1)
    roof = np.array([[160, 145], [285, 75], [410, 145]], dtype=np.int32)
    cv2.fillPoly(scene, [roof], (115, 65, 45))
    cv2.rectangle(scene, (265, 215), (305, 290), (45, 35, 30), thickness=-1)
    for wx in (205, 330):
        cv2.rectangle(scene, (wx, 175), (wx + 35, 205), (90, 165, 205), thickness=-1)

    # Subtle low-intensity grid in the dark ground to highlight CLAHE local detail recovery
    for x in range(420, 600, 20):
        cv2.line(scene, (x, 305), (x, 405), (35, 95, 40), thickness=2)
    for y in range(305, 410, 20):
        cv2.line(scene, (420, y), (600, y), (35, 95, 40), thickness=2)

    cv2.putText(
        scene,
        "CSST106 LAB 3",
        (30, 375),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (225, 225, 225),
        2,
        cv2.LINE_AA,
    )

    # Compress contrast into narrow [65, 150] intensity band + mild sensor noise
    compressed = 65.0 + (scene.astype(np.float32) / 255.0) * 85.0
    noise = rng.normal(0, 2.5, scene.shape)
    low_contrast = np.clip(compressed + noise, 0, 255).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), low_contrast)
    return output_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "sample_low_contrast.png"
    saved = create_low_contrast_image(target)
    print(f"Created low-contrast sample image at: {saved}")

