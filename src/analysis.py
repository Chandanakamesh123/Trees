"""Image analysis used by the web app: tree detection on a top-down photo."""
import cv2

from src.canopy import chm_from_intensity, segment_trees

TARGET_WIDTH = 1240  # detection settings are tuned for this working width


def analyze_image(img_bgr, sigma=6.0, min_distance=16, height_fraction=0.3):
    """Detect individual tree crowns. Returns a dict with the count and intermediates."""
    h, w = img_bgr.shape[:2]
    scale = TARGET_WIDTH / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    img = cv2.resize(img_bgr, (TARGET_WIDTH, int(round(h * scale))), interpolation=interp)

    chm = chm_from_intensity(img)
    labels, count, chm_smooth, coords = segment_trees(
        chm, sigma=sigma, min_distance=min_distance, height_fraction=height_fraction)
    return {"image": img, "labels": labels, "count": count,
            "chm": chm_smooth, "coords": coords}
