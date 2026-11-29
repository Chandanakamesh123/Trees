"""End-to-end pipeline: image -> depth -> pseudo-LiDAR -> canopy -> tree count -> forecast.

Example:
    python run_pipeline.py --image data/sample/sample_2.jpg --out outputs --model-type MiDaS_small
"""
import argparse
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.canopy import chm_from_depth, chm_from_intensity, segment_trees
from src.growth_forecast import forecast_trees, train_model

DEFAULT_SOIL = {"pH": 6.5, "Moisture": 42, "Nitrogen": 280,
                "Phosphorus": 50, "Potassium": 210, "Organic_Carbon": 0.75}


def save_fig(img, title, path, cmap=None):
    h, w = img.shape[:2]
    plt.figure(figsize=(6, 6 * h / w + 0.5))
    plt.imshow(img, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def process(img, depth, out, chm_source="intensity", sigma=6.0, min_distance=16,
            height_fraction=0.3, years=5, soil_csv=None):
    """Canopy model, tree segmentation, figures, and growth forecast."""
    os.makedirs(out, exist_ok=True)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    save_fig(depth, "Estimated Depth (relative)", os.path.join(out, "depth.png"), "inferno")

    chm = chm_from_intensity(img) if chm_source == "intensity" else chm_from_depth(depth)
    labels, tree_count, chm_smooth, coords = segment_trees(
        chm, sigma=sigma, min_distance=min_distance, height_fraction=height_fraction)
    save_fig(chm_smooth, "Smoothed Canopy Height Model", os.path.join(out, "chm.png"), "viridis")

    plt.figure(figsize=(6, 6 * h / w + 0.5))
    plt.imshow(rgb)
    plt.imshow(np.ma.masked_equal(labels, 0), cmap="tab20", alpha=0.35)
    if len(coords):
        plt.scatter(coords[:, 1], coords[:, 0], c="red", s=6)
    plt.title(f"Tree Segmentation: {tree_count} trees")
    plt.axis("off")
    plt.savefig(os.path.join(out, "segmentation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    model, synthetic = train_model(soil_csv)
    rate, future = forecast_trees(model, DEFAULT_SOIL, tree_count, years)
    report = {
        "tree_count": tree_count,
        "canopy_source": chm_source,
        "annual_growth_rate": round(rate, 4),
        "years": years,
        "projected_tree_count": future,
        "forecast_uses_synthetic_data": synthetic,
    }
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="Top-down/aerial RGB image")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model-type", default="DPT_Large",
                    choices=["DPT_Large", "DPT_Hybrid", "MiDaS_small"])
    ap.add_argument("--chm-source", default="intensity", choices=["intensity", "depth"],
                    help="Canopy surface for tree detection (intensity works best on top-down photos)")
    ap.add_argument("--sigma", type=float, default=6.0, help="Smoothing strength")
    ap.add_argument("--min-distance", type=int, default=16, help="Min pixels between treetops")
    ap.add_argument("--height-fraction", type=float, default=0.3, help="Canopy threshold")
    ap.add_argument("--soil-csv", default=None, help="Optional labelled soil CSV")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--no-pointcloud", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    from src.depth_estimation import estimate_depth
    depth = estimate_depth(img, args.model_type)
    np.save(os.path.join(args.out, "depth.npy"), depth)

    if not args.no_pointcloud:
        try:
            from src.pointcloud import depth_to_pointcloud, save_pointcloud
            pcd = depth_to_pointcloud(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), depth)
            save_pointcloud(pcd, os.path.join(args.out, "pseudo_lidar.ply"))
        except Exception as e:  # e.g. Open3D missing system libraries
            print(f"WARNING: point cloud skipped ({e}). Continuing without it.")

    report = process(img, depth, args.out, args.chm_source, args.sigma,
                     args.min_distance, args.height_fraction, args.years, args.soil_csv)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()