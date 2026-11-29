"""Streamlit web app: upload a tree photo -> tree count -> soil-based forecast."""
import datetime
import glob
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis import analyze_image
from src.soil_model import (PARAMS, annual_rate, forecast_series, predict_rate,
                            soil_report, train_from_csv)
from src.visualize import colorize, overlay_segmentation

st.set_page_config(page_title="Tree Count & Growth Forecast", page_icon="🌳", layout="wide")
THIS_YEAR = datetime.date.today().year


@st.cache_data(show_spinner="Detecting trees...")
def run_detection(image_bytes, sigma, min_distance, height_fraction):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return analyze_image(img, sigma, min_distance, height_fraction)


@st.cache_resource(show_spinner="Loading MiDaS depth model (first time is slow)...")
def run_depth(image_bytes):
    from src.depth_estimation import estimate_depth
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return estimate_depth(img, "MiDaS_small")


st.title("🌳 Tree Count & Growth Forecast")
st.caption("Upload a top-down (drone/aerial) photo, enter your soil test results and a "
           "target year, and get the tree count and an estimated increase or decrease.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Detection settings")
    sigma = st.slider("Smoothing (sigma)", 2.0, 12.0, 6.0, 0.5,
                      help="Higher = fewer, larger trees")
    min_distance = st.slider("Min distance between treetops (px)", 6, 40, 16,
                             help="Higher = fewer trees")
    height_fraction = st.slider("Canopy threshold", 0.05, 0.6, 0.30, 0.05)
    show_depth = st.checkbox("Also show MiDaS depth map (slow on CPU)", value=False)

    st.header("Forecast assumptions")
    best = st.slider("Net yearly change on ideal soil (%)", 0.0, 15.0, 6.0, 0.5) / 100
    worst = st.slider("Net yearly change on very poor soil (%)", -15.0, 0.0, -4.0, 0.5) / 100
    csv_file = st.file_uploader("Optional: labelled soil CSV (real data)", type=["csv"],
                                help="Columns: pH, Moisture, Nitrogen, Phosphorus, "
                                     "Potassium, Organic_Carbon, growth_rate")

# ---------------- Step 1: image ----------------
st.header("1. Tree image")
samples = sorted(glob.glob("data/sample/*.jpg") + glob.glob("data/sample/*.png"))
uploaded = st.file_uploader("Upload a top-down tree photo", type=["jpg", "jpeg", "png"])
sample_choice = None
if samples:
    sample_choice = st.selectbox("...or try a sample image", ["(none)"] + samples)

image_bytes = None
if uploaded is not None:
    image_bytes = uploaded.getvalue()
elif sample_choice and sample_choice != "(none)":
    with open(sample_choice, "rb") as f:
        image_bytes = f.read()

if image_bytes is None:
    st.info("Upload an image (or pick a sample) to begin.")
    st.stop()

result = run_detection(image_bytes, sigma, min_distance, height_fraction)
if result is None:
    st.error("Could not read this image. Please upload a valid JPG or PNG.")
    st.stop()

detected = result["count"]
c1, c2 = st.columns(2)
with c1:
    st.subheader("Original")
    st.image(cv2.cvtColor(result["image"], cv2.COLOR_BGR2RGB))
with c2:
    st.subheader("Detected trees")
    st.image(overlay_segmentation(result["image"], result["labels"], result["coords"]))
st.metric("Trees detected in this image", detected)
st.caption("Counts visible tree crowns in the photo only. Dense or overlapping canopies "
           "are harder to separate, so use the sliders to tune, or correct the number below.")

if show_depth:
    try:
        depth = run_depth(image_bytes)
        st.subheader("Estimated depth (relative)")
        st.image(colorize(depth, cv2.COLORMAP_INFERNO))
    except Exception as e:
        st.warning(f"Depth map unavailable: {e}")

# ---------------- Step 2: soil + year ----------------
st.header("2. Soil test results and target year")
with st.form("forecast_form"):
    cols = st.columns(3)
    soil = {}
    for i, (key, p) in enumerate(PARAMS.items()):
        with cols[i % 3]:
            unit = f" ({p['unit']})" if p["unit"] else ""
            soil[key] = st.number_input(p["label"] + unit, value=float(p["default"]),
                                        step=float(p["step"]), min_value=0.0)
    cc1, cc2 = st.columns(2)
    with cc1:
        target_year = st.number_input("Predict for year", min_value=THIS_YEAR + 1,
                                      max_value=THIS_YEAR + 50, value=THIS_YEAR + 5, step=1)
    with cc2:
        base_count = st.number_input("Current tree count (edit to correct detection)",
                                     min_value=0, value=int(detected), step=1)
    submitted = st.form_submit_button("Predict tree count")

# ---------------- Step 3: results ----------------
if submitted:
    years = int(target_year) - THIS_YEAR
    score, table = soil_report(soil)

    if csv_file is not None:
        try:
            model = train_from_csv(csv_file)
            rate = predict_rate(model, soil)
            source = "your uploaded CSV (Random Forest)"
        except Exception as e:
            st.warning(f"Could not use the CSV ({e}). Using the default soil model.")
            rate, source = annual_rate(score, best, worst), "default rule-based soil model"
    else:
        rate, source = annual_rate(score, best, worst), "default rule-based soil model"

    series = forecast_series(int(base_count), rate, years)
    predicted = series[-1]
    change = predicted - int(base_count)

    st.header(f"3. Forecast for {int(target_year)}")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Trees in {int(target_year)}", predicted, delta=f"{change:+d} vs now")
    m2.metric("Net yearly change", f"{rate * 100:+.2f}%")
    m3.metric("Soil suitability", f"{score * 100:.0f}/100")

    if change > 0:
        st.success(f"Estimated increase of {change} trees by {int(target_year)}.")
    elif change < 0:
        st.error(f"Estimated decrease of {abs(change)} trees by {int(target_year)}.")
    else:
        st.info("No net change expected.")

    chart = pd.DataFrame({"Year": [THIS_YEAR + t for t in range(years + 1)],
                          "Trees": series}).set_index("Year")
    st.line_chart(chart)

    st.subheader("How your soil scored")
    st.dataframe(table, hide_index=True)
    weakest = table.sort_values("Score (0-1)").iloc[0]
    if weakest["Score (0-1)"] < 0.8:
        st.write(f"Weakest factor: **{weakest['Parameter']}** "
                 f"({weakest['Rating'].lower()}). Improving it would raise the forecast.")

    st.caption(f"Rate source: {source}. This is a scenario estimate: the soil scoring "
               "ranges are general agronomic guidance and the growth/decline rates are "
               "assumptions you can change in the sidebar. It does not account for "
               "planting, harvesting, disease, fire or climate. For real predictions, "
               "upload a CSV of measured data.")
