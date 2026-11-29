"""End-to-end pipeline: image -> depth -> pseudo-LiDAR -> canopy -> tree count -> forecast.

Example:
    python run_pipeline.py --image data/sample/aerial.jpg --out outputs
"""
import argparse
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.canopy import chm_from_depth, segment_trees
from src.growth_forecast import forecast_trees, train_model

DEFAULT_SOIL = {"pH": 6.5, "Moisture": 42, "Nitrogen": 280,
                "Phosphorus": 50, "Potassium": 210, "Organic_Carbon": 0.75}


def save_fig(img, title, path, cmap=None):
    plt.figure(figsize=(6, 6))
    plt.imshow(img, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="Top-down/aerial RGB image")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model-type", default="DPT_Large",
                    choices=["DPT_Large", "DPT_Hybrid", "MiDaS_small"])
    ap.add_argument("--soil-csv", default=None, help="Optional labelled soil CSV")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--no-pointcloud", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    # 1. Depth estimation
    from src.depth_estimation import estimate_depth
    depth = estimate_depth(img, args.model_type)
    np.save(os.path.join(args.out, "depth.npy"), depth)
    save_fig(depth, "Estimated Depth (relative)", os.path.join(args.out, "depth.png"), "inferno")

    # 2. Pseudo-LiDAR point cloud
    if not args.no_pointcloud:
        from src.pointcloud import depth_to_pointcloud, save_pointcloud
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pcd = depth_to_pointcloud(rgb, depth)
        save_pointcloud(pcd, os.path.join(args.out, "pseudo_lidar.ply"))

    # 3. Canopy height model + tree segmentation
    chm = chm_from_depth(depth)
    labels, tree_count, chm_smooth, coords = segment_trees(chm)
    save_fig(chm_smooth, "Smoothed Canopy Height Model", os.path.join(args.out, "chm.png"), "viridis")
    plt.figure(figsize=(6, 6))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.imshow(np.ma.masked_equal(labels, 0), cmap="tab20", alpha=0.5)
    if len(coords):
        plt.scatter(coords[:, 1], coords[:, 0], c="red", s=8)
    plt.title(f"Tree Segmentation: {tree_count} trees")
    plt.axis("off")
    plt.savefig(os.path.join(args.out, "segmentation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Growth forecast (demo unless --soil-csv is supplied)
    model, synthetic = train_model(args.soil_csv)
    rate, future = forecast_trees(model, DEFAULT_SOIL, tree_count, args.years)

    report = {
        "tree_count": tree_count,
        "annual_growth_rate": round(rate, 4),
        "years": args.years,
        "projected_tree_count": future,
        "forecast_uses_synthetic_data": synthetic,
    }
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
