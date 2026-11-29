"""Canopy height model (CHM) and individual tree segmentation."""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def chm_from_depth(depth):
    """Top-down (aerial/drone) view: height above the farthest surface = max - depth."""
    return (depth.max() - depth).astype(np.float32)


def chm_from_points(xyz, resolution=1.0, ground_percentile=5):
    """Rasterise an (N, 3) point array (x, y, z) into a CHM using the max z per cell.

    Works for real LiDAR (e.g. loaded with laspy) as well as pseudo-LiDAR.
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    z = z - np.percentile(z, ground_percentile)
    w = int((x.max() - x.min()) / resolution) + 1
    h = int((y.max() - y.min()) / resolution) + 1
    cols = ((x - x.min()) / resolution).astype(int)
    rows = ((y.max() - y) / resolution).astype(int)
    chm = np.zeros((h, w), dtype=np.float32)
    np.maximum.at(chm, (rows, cols), z)
    return np.clip(chm, 0, None)


def segment_trees(chm, sigma=2.0, min_distance=10, height_fraction=0.35):
    """Smooth the CHM, find treetops (local maxima) and run watershed.

    height_fraction: canopy threshold as a fraction of the maximum smoothed height.
    Returns (labels, tree_count, chm_smooth, treetop_coords).
    """
    chm_smooth = gaussian_filter(np.nan_to_num(chm, nan=0.0), sigma=sigma)
    threshold = height_fraction * chm_smooth.max()
    canopy_mask = chm_smooth > threshold

    coords = peak_local_max(
        chm_smooth, min_distance=min_distance, threshold_abs=threshold
    )
    markers = np.zeros(chm_smooth.shape, dtype=int)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    labels = watershed(-chm_smooth, markers, mask=canopy_mask)
    return labels, int(len(coords)), chm_smooth, coords
