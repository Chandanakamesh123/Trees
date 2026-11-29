"""Drawing helpers for the web app."""
import cv2
import numpy as np


def overlay_segmentation(img_bgr, labels, coords, alpha=0.35):
    """Blend colored tree-crown regions onto the image and mark treetops. Returns RGB."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rng = np.random.default_rng(0)
    palette = rng.integers(40, 255, size=(int(labels.max()) + 1, 3)).astype(np.float32)
    palette[0] = 0
    colored = palette[labels]
    mask = labels > 0
    out = rgb.astype(np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * colored[mask]
    out = out.astype(np.uint8)
    for r, c in coords:
        cv2.circle(out, (int(c), int(r)), 4, (255, 0, 0), -1)
    return out


def colorize(arr, colormap=cv2.COLORMAP_VIRIDIS):
    """Normalise a 2-D array to 0-255 and apply a colormap. Returns RGB."""
    a = arr.astype(np.float32)
    a = (255 * (a - a.min()) / (a.max() - a.min() + 1e-8)).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(a, colormap), cv2.COLOR_BGR2RGB)
