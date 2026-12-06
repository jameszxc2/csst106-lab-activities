"""Generate sample_image.jpg and a transformed sample_query.jpg for CSST106 Lab 4."""

from pathlib import Path
import cv2
import numpy as np


def build_textured_scene(width: int = 640, height: int = 440) -> np.ndarray:
    """Create a rich scene with corners, blobs, patterns, and landmarks for feature detection."""
    rng = np.random.default_rng(106)
    img = np.full((height, width, 3), (215, 225, 235), dtype=np.uint8)

    # Subtle textured background
    texture = rng.integers(-10, 11, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + texture, 0, 255).astype(np.uint8)

    # Multi-scale blobs & circles (strong Hessian/DoG responses)
    for center, radius, color in [
        ((130, 120), 48, (40, 95, 210)),
        ((130, 120), 26, (230, 235, 245)),
        ((130, 120), 10, (30, 45, 120)),
        ((510, 115), 42, (35, 165, 90)),
        ((510, 115), 20, (240, 220, 60)),
    ]:
        cv2.circle(img, center, radius, color, thickness=-1)
        cv2.circle(img, center, radius, (25, 25, 25), thickness=2)

    # Checkerboard patch (strong corner features)
    x0, y0, cell = 65, 245, 24
    for r in range(5):
        for c in range(6):
            fill = (25, 25, 25) if (r + c) % 2 == 0 else (240, 240, 240)
            cv2.rectangle(
                img,
                (x0 + c * cell, y0 + r * cell),
                (x0 + (c + 1) * cell, y0 + (r + 1) * cell),
                fill,
                thickness=-1,
            )

    # Central architectural/geometric landmark
    cv2.rectangle(img, (250, 160), (420, 325), (165, 95, 145), thickness=-1)
    cv2.rectangle(img, (250, 160), (420, 325), (30, 30, 30), thickness=3)
    roof = np.array([[230, 160], [335, 75], [440, 160]], dtype=np.int32)
    cv2.fillPoly(img, [roof], (130, 65, 45))
    cv2.polylines(img, [roof], True, (25, 25, 25), 2)
    for wx in (275, 360):
        cv2.rectangle(img, (wx, 195), (wx + 35, 235), (245, 235, 175), thickness=-1)
        cv2.rectangle(img, (wx, 195), (wx + 35, 235), (30, 30, 30), thickness=2)
    cv2.rectangle(img, (318, 255), (355, 325), (45, 40, 35), thickness=-1)

    # Star polygon on the lower right
    star_pts = []
    cx, cy = 515, 300
    for i in range(10):
        angle = i * np.pi / 5.0 - np.pi / 2.0
        r = 58 if i % 2 == 0 else 24
        star_pts.append([int(cx + r * np.cos(angle)), int(cy + r * np.sin(angle))])
    star = np.array(star_pts, dtype=np.int32)
    cv2.fillPoly(img, [star], (30, 185, 240))
    cv2.polylines(img, [star], True, (25, 25, 25), 2)

    cv2.putText(
        img,
        "CSST106 LAB 4",
        (235, 395),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (30, 40, 55),
        2,
        cv2.LINE_AA,
    )
    return img


def create_sample_images(lab_dir: Path) -> tuple[Path, Path]:
    """Save sample_image.jpg and a rotated/scaled sample_query.jpg for matching."""
    base = build_textured_scene()
    base_path = lab_dir / "sample_image.jpg"
    cv2.imwrite(str(base_path), base, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Create transformed query image (rotated 22 degrees, scaled 0.85x)
    h, w = base.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=22.0, scale=0.85)
    query = cv2.warpAffine(base, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    query_path = lab_dir / "sample_query.jpg"
    cv2.imwrite(str(query_path), query, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return base_path, query_path


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    img_path, qry_path = create_sample_images(out_dir)
    print(f"Created sample_image.jpg : {img_path}")
    print(f"Created sample_query.jpg : {qry_path}")

