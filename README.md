# Pseudo-LiDAR Tree Analysis

Estimate depth from a **single RGB image**, convert it into a **pseudo-LiDAR 3D point cloud**, and use a **canopy height model (CHM)** to count individual trees and project stand growth.

**Pipeline:**
RGB image → MiDaS depth estimation → pseudo-LiDAR point cloud (3D view) · canopy surface → watershed tree segmentation → tree count → growth forecast

## Features

- **Monocular depth estimation** using Intel MiDaS (`DPT_Large`, `DPT_Hybrid`, or `MiDaS_small`)
- **Pseudo-LiDAR generation**: back-projects RGB-D data into a colored 3D point cloud with Open3D
- **Canopy surface** for tree detection: image brightness (default, best for top-down photos), the MiDaS depth map, or any real LiDAR point cloud via `laspy`
- **Individual tree detection**: Gaussian smoothing, local-maxima treetop detection, and marker-controlled watershed segmentation
- **Growth forecast**: soil-feature regression (Random Forest) that projects the tree count several years ahead

## Project Structure

```
Trees/
├── app.py                   # Streamlit web app
├── run_pipeline.py          # Command-line pipeline
├── requirements.txt         # Dependencies
├── LICENSE
├── src/
│   ├── depth_estimation.py  # MiDaS depth prediction
│   ├── pointcloud.py        # RGB-D to point cloud
│   ├── canopy.py            # CHM and tree segmentation
│   ├── growth_forecast.py   # CSV-trained growth model (CLI)
│   ├── soil_model.py        # Soil score and forecast (web app)
│   ├── analysis.py          # Tree detection for the web app
│   └── visualize.py         # Overlay drawing
├── data/sample/             # Place input images here
└── outputs/                 # Generated results
```

## Web App (browser)

Upload a tree photo, enter soil test values and a target year, and get the tree count plus an estimated increase or decrease.

```bash
streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false
```

In GitHub Codespaces, a popup offers **Open in Browser** (or open the **Ports** tab and click the globe icon next to port 8501).

How it works:
1. **Tree count:** detects individual tree crowns in the uploaded top-down photo.
2. **Soil score:** scores pH, moisture, N, P, K and organic carbon (0 to 1) against general agronomic ranges.
3. **Forecast:** converts the soil score into a net yearly change in tree count and projects it to your chosen year, so poor soil can give a decrease and good soil an increase.

The soil ranges follow general guidance, but the weights and growth/decline rates are **assumptions** you can change in the sidebar. For real predictions, upload a CSV of measured data (columns `pH, Moisture, Nitrogen, Phosphorus, Potassium, Organic_Carbon, growth_rate`).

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
| `--chm-source` | `intensity` (default, brightness-based) or `depth` |
| `--sigma` | Smoothing strength (default 6). Lower finds more, smaller trees |
| `--min-distance` | Minimum pixels between treetops (default 16) |
| `--height-fraction` | Canopy threshold (default 0.3) |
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

## Results

Example run on `data/sample/sample_2.jpg` (conifer canopy, top-down drone view):

![Depth map](images/depth.png)
![Canopy surface](images/chm.png)
![Tree segmentation](images/segmentation.png)

The pipeline detected **173 treetops** with default settings. This count has not been checked against a hand count, so treat it as an estimate.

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

- **MiDaS depth is not informative for top-down photos.** The model reads a nadir image as a perspective scene, producing a smooth gradient without individual crowns. For this reason tree detection uses image brightness by default, and the depth map is used for the pseudo-LiDAR 3D view.
- **Brightness is a proxy, not a height measurement.** It works when crowns are lit and separated by shadow, and is less reliable on flat lighting or heavily overlapping canopies.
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

## License

MIT
