"""Soil-based growth-rate model and tree-count projection.

IMPORTANT: without a real labelled soil dataset this module trains on SYNTHETIC
data. The forecast is then a demonstration of the workflow, not a scientific
prediction. Pass your own CSV (soil features + a `growth_rate` column) to use
real data.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURES = ["pH", "Moisture", "Nitrogen", "Phosphorus", "Potassium", "Organic_Carbon"]


def _synthetic_dataset(n=500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "pH": rng.uniform(5.0, 8.0, n),
        "Moisture": rng.uniform(15, 70, n),
        "Nitrogen": rng.uniform(100, 400, n),
        "Phosphorus": rng.uniform(10, 90, n),
        "Potassium": rng.uniform(80, 350, n),
        "Organic_Carbon": rng.uniform(0.2, 1.5, n),
    })
    # Made-up relationship: peak near pH 6.5, helped by moisture/nutrients/carbon
    rate = (
        0.02
        + 0.03 * np.exp(-((df.pH - 6.5) ** 2) / 1.5)
        + 0.0004 * df.Moisture
        + 0.00003 * df.Nitrogen
        + 0.01 * df.Organic_Carbon
        + rng.normal(0, 0.003, n)
    )
    df["growth_rate"] = rate.clip(0, 0.2)
    return df


def train_model(csv_path=None):
    """Train a RandomForest growth-rate model. Returns (model, is_synthetic)."""
    synthetic = csv_path is None
    if synthetic:
        warnings.warn("No soil CSV given: training on SYNTHETIC demo data.")
        df = _synthetic_dataset()
    else:
        df = pd.read_csv(csv_path)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(df[FEATURES], df["growth_rate"])
    return model, synthetic


def forecast_trees(model, soil: dict, tree_count: int, years: int = 5):
    sample = pd.DataFrame([soil])[FEATURES]
    rate = float(np.clip(model.predict(sample)[0], 0.0, 0.2))
    future = int(round(tree_count * (1 + rate) ** years))
    return rate, future
