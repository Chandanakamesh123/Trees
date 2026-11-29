"""Soil-test suitability score and tree-count forecast.

IMPORTANT: this is a transparent, rule-based model. The "ideal" ranges follow
common agronomic soil-test guidance (e.g. Indian Soil Health Card style units:
available N, P, K in kg/ha, organic carbon in %), but the weights and the
growth/decline rates are ASSUMPTIONS, not calibrated on measured tree data.
Treat forecasts as scenario estimates, not scientific predictions.
"""
import pandas as pd

# trapezoid = (zero_below, full_from, full_to, zero_above)
PARAMS = {
    "pH": dict(label="Soil pH", unit="", default=6.5, weight=0.25,
               trap=(4.0, 6.0, 7.5, 9.0), step=0.1),
    "Moisture": dict(label="Soil moisture", unit="%", default=40.0, weight=0.20,
                     trap=(5, 30, 60, 90), step=1.0),
    "Nitrogen": dict(label="Available nitrogen (N)", unit="kg/ha", default=300.0,
                     weight=0.15, trap=(50, 280, 700, 1200), step=10.0),
    "Phosphorus": dict(label="Available phosphorus (P)", unit="kg/ha", default=25.0,
                       weight=0.10, trap=(2, 11, 60, 150), step=1.0),
    "Potassium": dict(label="Available potassium (K)", unit="kg/ha", default=200.0,
                      weight=0.10, trap=(30, 110, 450, 900), step=10.0),
    "Organic_Carbon": dict(label="Organic carbon", unit="%", default=0.75,
                           weight=0.20, trap=(0.1, 0.5, 2.0, 4.0), step=0.05),
}


def trapezoid(x, a, b, c, d):
    """0 below a, rises to 1 at b, stays 1 until c, falls to 0 at d."""
    if x <= a or x >= d:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    if x <= c:
        return 1.0
    return (d - x) / (d - c)


def soil_report(soil: dict):
    """Return (overall_score 0..1, DataFrame with per-parameter scores)."""
    rows, total = [], 0.0
    for key, p in PARAMS.items():
        sub = trapezoid(float(soil[key]), *p["trap"])
        total += sub * p["weight"]
        rating = "Good" if sub >= 0.8 else ("Moderate" if sub >= 0.4 else "Poor")
        rows.append({
            "Parameter": p["label"],
            "Value": f"{soil[key]} {p['unit']}".strip(),
            "Score (0-1)": round(sub, 2),
            "Weight": p["weight"],
            "Rating": rating,
        })
    return round(total, 3), pd.DataFrame(rows)


def annual_rate(score, best_rate=0.06, worst_rate=-0.04):
    """Net yearly change in tree count: worst_rate at score 0, best_rate at score 1."""
    return worst_rate + (best_rate - worst_rate) * score


def forecast_series(count, rate, years):
    """Tree count for each year 0..years (compound change, rounded)."""
    return [int(round(count * (1 + rate) ** t)) for t in range(years + 1)]


def train_from_csv(csv_path):
    """Optional: learn the yearly rate from a labelled CSV of real observations.

    The CSV needs the soil columns (pH, Moisture, Nitrogen, Phosphorus,
    Potassium, Organic_Carbon) and a numeric `growth_rate` column (e.g. 0.03 = +3%/yr).
    """
    from sklearn.ensemble import RandomForestRegressor

    df = pd.read_csv(csv_path)
    feats = list(PARAMS)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(df[feats], df["growth_rate"])
    return model


def predict_rate(model, soil: dict):
    row = pd.DataFrame([soil])[list(PARAMS)]
    return float(max(-0.5, min(0.5, model.predict(row)[0])))
