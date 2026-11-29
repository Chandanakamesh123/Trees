# Trees
# Pseudo-LiDAR Tree Analysis

Estimate depth from a **single RGB image**, convert it into a **pseudo-LiDAR 3D point cloud**, and use a **canopy height model (CHM)** to count individual trees and project stand growth.

**Pipeline:**
RGB image → MiDaS depth estimation → pseudo-LiDAR point cloud → canopy height model → watershed tree segmentation → tree count → growth forecast

## Features

- **Monocular depth estimation** using Intel MiDaS (`DPT_Large`, `DPT_Hybrid`, or `MiDaS_small`)
- **Pseudo-LiDAR generation**: back-projects RGB-D data into a colored 3D point cloud with Open3D
- **Canopy Height Model (CHM)** built from the depth map, or from any real LiDAR point cloud via `laspy`
- **Individual tree detection**: Gaussian smoothing, local-maxima treetop detection, and marker-controlled watershed segmentation
- **Growth forecast**: soil-feature regression (Random Forest) that projects the tree count several years ahead

## Project Structure

```
Trees/
├── run_pipeline.py          # Main entry point
├── requirements.txt         # Dependencies
├── src/
│   ├── depth_estimation.py  # MiDaS depth prediction
│   ├── pointcloud.py        # RGB-D to point cloud
│   ├── canopy.py            # CHM and tree segmentation
│   └── growth_forecast.py   # Soil-based growth forecast
├── data/sample/             # Place input images here
└── outputs/                 # Generated results
```

## Installation

```bash
git clone https://github.com/Chandanakamesh123/Trees.git
cd Trees
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Place a top-down (aerial or drone) image in `data/sample/` and run:

```bash
python run_pipeline.py --image data/sample/aerial.jpg --out outputs
```

**Options**

| Option | Description |
|---|---|
| `--model-type` | `DPT_Large` (default), `DPT_Hybrid`, or `MiDaS_small` (fastest on CPU) |
| `--soil-csv` | Path to a labelled soil dataset for the growth model |
| `--years` | Forecast horizon in years (default 5) |
| `--no-pointcloud` | Skip point cloud generation |

## Outputs

Results are saved in `outputs/`:

- `depth.png`: estimated depth map
- `chm.png`: smoothed canopy height model
- `segmentation.png`: detected trees overlaid on the image
- `pseudo_lidar.ply`: 3D point cloud (open with Open3D or MeshLab)
- `report.json`: tree count and growth forecast

## Using Real LiDAR Data

```python
import laspy
import numpy as np
from src.canopy import chm_from_points, segment_trees

las = laspy.read("scan.las")
chm = chm_from_points(np.c_[las.x, las.y, las.z], resolution=1.0)
labels, count, *_ = segment_trees(chm, min_distance=3, height_fraction=0.2)
print("Trees detected:", count)
```

## Limitations

- **Depth is relative, not metric.** MiDaS produces scale-ambiguous depth, so heights are not real-world metres.
- **Camera intrinsics are assumed**, not calibrated.
- **Best with top-down (aerial or drone) imagery**, where the depth-based CHM is meaningful.
- **The growth forecast is a demonstration** unless you provide `--soil-csv` with real data (columns: `pH, Moisture, Nitrogen, Phosphorus, Potassium, Organic_Carbon, growth_rate`). Without it, the model trains on synthetic data.
- Tree-count accuracy has not yet been validated against ground-truth counts.

## Tech Stack

Python, PyTorch, MiDaS, OpenCV, Open3D, NumPy, SciPy, scikit-image, scikit-learn, laspy

## Future Work

- Validate tree counts against labelled datasets
- Calibrate depth using real LiDAR
- Add stereo or multi-view depth estimation
- Replace the demo forecast with measured growth data

## Author

**Chandana Kamesh**
[GitHub](https://github.com/Chandanakamesh123)
