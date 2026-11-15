"""
Real-Time Multi-Region Flood Prediction Web Application
Built with Streamlit and Scikit-Learn Random Forest Classifier
Loads handcrafted historical CSV sensor datasets from the local data/ directory.
Seamlessly replace any CSV file with real-world sensor records when required.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="Flood Risk Information and Early Warning System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌊 Flood Risk Information and Early Warning System")
st.markdown(
    "Select from **14 preset geographic regions** loaded directly from physical CSV files in the `data/` folder. "
    "Each region contains historical sensor records for a **variable number of monitored rivers**. "
    "A **Random Forest Classifier** trains on the regional dataset to deliver live flood predictions based on current conditions."
)

DATA_DIR = "data"

# ---------------------------------------------------------
# 14 Preset Regions Metadata
# ---------------------------------------------------------
PRESET_REGIONS = [
    {
        "name": "Thiruvananthapuram",
        "slug": "thiruvananthapuram",
        "default_thresholds": {}
    },
    {
        "name": "Thrissur",
        "slug": "thrissur",
        "default_thresholds": {}
    },
    {
        "name": "Palakkad",
        "slug": "palakkad",
        "default_thresholds": {}
    },
    {
        "name": "Malappuram",
        "slug": "malappuram",
        "default_thresholds": {}
    },
    {
        "name": "Pathanamthitta",
        "slug": "pathanamthitta",
        "default_thresholds": {}
    },
    {
        "name": "Wayanad",
        "slug": "wayanad",
        "default_thresholds": {}
    },
    {
        "name": "Kottayam",
        "slug": "kottayam",
        "default_thresholds": {}
    },
    {
        "name": "Kozhikode",
        "slug": "kozhikode",
        "default_thresholds": {}
    },
    {
        "name": "Alappuzha",
        "slug": "alappuzha",
        "default_thresholds": {}
    },
    {
        "name": "Kollam",
        "slug": "kollam",
        "default_thresholds": {}
    },
    {
        "name": "Kasaragod",
        "slug": "kasaragod",
        "default_thresholds": {}
    },
    {
        "name": "Ernakulam",
        "slug": "ernakulam",
        "default_thresholds": {}
    },
    {
        "name": "Kannur",
        "slug": "kannur",
        "default_thresholds": {}
    },
    {
        "name": "Idukki",
        "slug": "idukki",
        "default_thresholds": {}
    },
]

REGIONS_MAP = {r["name"]: r for r in PRESET_REGIONS}

# ---------------------------------------------------------
# Dynamic CSV Loading & Schema Detection
# ---------------------------------------------------------
@st.cache_data
def load_region_csv(csv_path: str):
    """Loads a regional historical dataset directly from disk."""
    if not os.path.exists(csv_path):
        return None
    return pd.read_csv(csv_path)

def parse_river_display_name(col_name: str) -> str:
    """Extracts a clean river label from column name like 'river_level_hudson_mainstream_m'."""
    clean = col_name
    for prefix in ["river_level_", "river_", "level_"]:
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    if clean.endswith("_m"):
        clean = clean[:-2]
    return clean.replace("_", " ").title()

# ---------------------------------------------------------
# Sidebar: Region Selector & Dataset Status
# ---------------------------------------------------------
st.sidebar.header("🗺️ 1. Select Region")

region_names = [r["name"] for r in PRESET_REGIONS]
selected_region_name = st.sidebar.selectbox(
    "Choose Geographic Region:",
    region_names,
    index=0,
    help="Select one of the 14 regions. Each is backed by an editable CSV file in data/."
)

selected_region = REGIONS_MAP[selected_region_name]
csv_filename = f"{selected_region['slug']}.csv"
csv_path = os.path.join(DATA_DIR, csv_filename)

st.sidebar.markdown(f"**Data File**: `{csv_path}`")

df_region = load_region_csv(csv_path)

if df_region is None or df_region.empty:
    st.sidebar.error(f"Missing data file: `{csv_path}`. Please verify the `data/` directory.")
    st.stop()

# Auto-detect columns from the CSV file
rainfall_col = "rainfall_mm" if "rainfall_mm" in df_region.columns else df_region.columns[0]
target_col = "flood" if "flood" in df_region.columns else df_region.columns[-1]

# River columns are all columns between rainfall and flood (or starting with river_level)
river_cols = [c for c in df_region.columns if c not in [rainfall_col, target_col]]
num_rivers = len(river_cols)

# Build River Info objects
rivers_info = []
for col in river_cols:
    river_display = parse_river_display_name(col)
    # Check default threshold or infer from 90th percentile of historical data
    default_thresh = selected_region["default_thresholds"].get(
        river_display,
        float(np.round(df_region[col].quantile(0.90), 2))
    )
    col_min = float(df_region[col].min())
    col_max = float(df_region[col].max())
    rivers_info.append({
        "col": col,
        "name": river_display,
        "flood_stage": default_thresh,
        "min": max(0.5, round(col_min * 0.7, 1)),
        "max": round(col_max * 1.4, 1),
        "mean": float(np.round(df_region[col].mean(), 2))
    })

st.sidebar.markdown(f"**Monitored Rivers Detected**: `{num_rivers}`")
with st.sidebar.expander("View Rivers & Flood Stages", expanded=False):
    for riv in rivers_info:
        st.write(f"- **{riv['name']}**: Flood Stage: **{riv['flood_stage']} m**")

st.sidebar.caption("💡 **Tip**: To replace with real data, simply overwrite the CSV file at `" + csv_path + "` with your own records.")

# Hyperparameters
st.sidebar.header("⚙️ 2. Random Forest Hyperparameters")
n_estimators = st.sidebar.slider("Number of Trees (n_estimators):", min_value=10, max_value=300, value=100, step=10)
max_depth = st.sidebar.slider("Max Tree Depth (max_depth):", min_value=2, max_value=20, value=8, step=1)
test_size = st.sidebar.slider("Test Split Size:", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
random_state = st.sidebar.number_input("Random Seed:", min_value=0, max_value=9999, value=42, step=1)

train_button = st.sidebar.button("🚀 Re-train Model for Region", type="primary")

# ---------------------------------------------------------
# Main Panel: Data Inspection, Training, and Prediction
# ---------------------------------------------------------
st.subheader(f"📍 {selected_region_name}")

# Regional metrics strip
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Historical Records", len(df_region))
col_m2.metric("Monitored Rivers", num_rivers)
flood_count = int((df_region[target_col] == 1).sum())
safe_count = int((df_region[target_col] == 0).sum())
col_m3.metric("Historical Flood Events", flood_count)
col_m4.metric("Safe Baseline Events", safe_count)

# Section 1: Historical Data Inspection
with st.expander(f"Inspect CSV Records: {csv_filename} ({len(df_region)} rows)", expanded=False):
    st.write(f"First 10 records from `{csv_path}`:")
    st.dataframe(df_region.head(10), use_container_width=True)
    st.write("**Feature Summary Statistics (Rainfall in mm, River Levels in meters):**")
    st.dataframe(df_region[[rainfall_col] + river_cols].describe().T, use_container_width=True)

# Section 2: Model Training
st.markdown("---")
st.subheader("🤖 Random Forest Model Training")

model_cache_key = f"rf_model_{selected_region['slug']}"
metrics_cache_key = f"metrics_{selected_region['slug']}"

should_train = train_button or (model_cache_key not in st.session_state)

if should_train:
    try:
        feature_cols = [rainfall_col] + river_cols
        clean_df = df_region[feature_cols + [target_col]].dropna()

        X = clean_df[feature_cols].values
        y = clean_df[target_col].astype(int).values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        st.session_state[model_cache_key] = model
        st.session_state[metrics_cache_key] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
            "feature_names": feature_cols,
            "importances": model.feature_importances_
        }
        st.success(f"✅ Random Forest model successfully trained on `{csv_filename}` ({len(feature_cols)} features: rainfall + {num_rivers} rivers).")
    except Exception as ex:
        st.error(f"Error during training: {ex}")

# Evaluation Metrics Display
metrics = st.session_state.get(metrics_cache_key)
if metrics is not None:
    eval1, eval2, eval3, eval4 = st.columns(4)
    eval1.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    eval2.metric("Precision", f"{metrics['precision']:.1%}")
    eval3.metric("Recall", f"{metrics['recall']:.1%}")
    eval4.metric("F1-Score", f"{metrics['f1']:.1%}")

    # Feature Importance Breakdown
    with st.expander("Feature Importance Breakdown", expanded=False):
        feat_df = pd.DataFrame({
            "Feature": [f.replace("river_level_", "").replace("_m", "").replace("_", " ").title() for f in metrics["feature_names"]],
            "Importance Weight": np.round(metrics["importances"], 4)
        }).sort_values(by="Importance Weight", ascending=False)
        st.dataframe(feat_df, use_container_width=True)

    cm = metrics["confusion_matrix"]
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        st.caption(f"**Test Set Breakdown**: True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | True Positives: {tp}")

# Section 3: Real-Time Current Sensor Inputs
st.markdown("---")
st.subheader(f"⚡ Current Data Points Input: {selected_region_name}")
st.write(
    f"Enter current rainfall and measured water levels for the **{num_rivers} monitored rivers** in `{selected_region_name}`. "
    "The model evaluates current readings in real-time."
)

rain_col, desc_col = st.columns([1, 2])
with rain_col:
    current_rainfall = st.number_input(
        "Current Rainfall (mm / 24h):",
        min_value=0.0,
        max_value=1000.0,
        value=75.0,
        step=5.0,
        help="24-hour cumulative rainfall measurement."
    )
with desc_col:
    st.info(
        f"**Source Dataset**: `{csv_path}`\n\n"
        f"Features: `rainfall_mm` + {num_rivers} river level sensors ({', '.join([r['name'] for r in rivers_info])})."
    )

st.write("**Monitored Rivers - Current Water Level Inputs (meters):**")

current_river_levels = []
river_status_info = []

num_cols = min(num_rivers, 3)
river_input_cols = st.columns(num_cols)

for idx, riv in enumerate(rivers_info):
    c_idx = idx % num_cols
    with river_input_cols[c_idx]:
        default_val = float(np.round(riv["mean"] * 1.1, 2))
        level_input = st.number_input(
            f"{riv['name']} (meters):",
            min_value=float(riv["min"]),
            max_value=float(riv["max"]),
            value=min(default_val, float(riv["max"])),
            step=0.1,
            key=f"sensor_{selected_region['slug']}_{riv['col']}",
            help=f"Normal average: {riv['mean']}m | Flood Warning Stage: {riv['flood_stage']}m"
        )
        current_river_levels.append(level_input)

        ratio = level_input / riv["flood_stage"]
        if ratio >= 1.0:
            st.caption(f":red[🚨 Breaching Flood Stage ({level_input:.2f}m / {riv['flood_stage']}m)]")
        elif ratio >= 0.85:
            st.caption(f":orange[⚠️ Near Bankfull ({level_input:.2f}m / {riv['flood_stage']}m)]")
        else:
            st.caption(f":green[✅ Normal Level ({level_input:.2f}m / {riv['flood_stage']}m)]")

        river_status_info.append({"name": riv["name"], "level": level_input, "flood_stage": riv["flood_stage"], "ratio": ratio})

# Section 4: Real-Time Prediction Output
model = st.session_state.get(model_cache_key)

if model is not None:
    current_vector = np.array([[current_rainfall] + current_river_levels])
    prediction = model.predict(current_vector)[0]
    probabilities = model.predict_proba(current_vector)[0]
    classes = model.classes_
    if 1 in classes:
        flood_index = list(classes).index(1)
        flood_prob =probabilities[flood_index]
    else:
        flood_prob =0.0

    st.markdown("### 🎯 Live Flood Prediction Result")
    r1, r2 = st.columns([1, 2])

    with r1:
        st.metric("Flood Probability", f"{flood_prob * 100:.1f}%")

    with r2:
        breached = [r["name"] for r in river_status_info if r["ratio"] >= 1.0]
        near = [r["name"] for r in river_status_info if 0.85 <= r["ratio"] < 1.0]

        if flood_prob >= 0.70:
            breach_str = f" Rivers exceeding flood stage: **{', '.join(breached)}**." if breached else ""
            st.error(
                f"🚨 **CRITICAL FLOOD WARNING (Class {prediction})**\n\n"
                f"Model estimates a **{flood_prob * 100:.1f}%** probability of flooding.{breach_str} "
                "Immediate civil defense alerts and flood barrier deployments are advised."
            )
        elif flood_prob >= 0.40:
            near_str = f" Rivers near bankfull capacity: **{', '.join(near)}**." if near else ""
            st.warning(
                f"⚠️ **FLOOD WATCH / ADVISORY (Class {prediction})**\n\n"
                f"Model estimates an elevated flood risk of **{flood_prob * 100:.1f}%**.{near_str} "
                "Heightened vigilance and drainage canal monitoring recommended."
            )
        else:
            st.success(
                f"✅ **NORMAL STATUS - NO FLOOD RISK (Class {prediction})**\n\n"
                f"All water levels and rainfall readings in {selected_region_name} are within safe limits "
                f"(Flood Probability: **{flood_prob * 100:.1f}%**)."
            )

    # Detailed sensor status table
    with st.expander("Detailed Sensor Readings & Threshold Breakdown", expanded=False):
        table_data = [
            {
                "Parameter": "Catchment Rainfall",
                "Current Reading": f"{current_rainfall:.1f} mm",
                "Warning Threshold": "100.0 mm",
                "Condition": "HEAVY" if current_rainfall > 90 else "NORMAL"
            }
        ] + [
            {
                "Parameter": f"River: {r['name']}",
                "Current Reading": f"{r['level']:.2f} m",
                "Warning Threshold": f"{r['flood_stage']:.2f} m",
                "Condition": "OVER FLOOD STAGE" if r['ratio'] >= 1.0 else ("NEAR BANKFULL" if r['ratio'] >= 0.85 else "NORMAL")
            }
            for r in river_status_info
        ]
        st.dataframe(pd.DataFrame(table_data), use_container_width=True)
else:
    st.info("Train the model using the sidebar button to activate real-time prediction.")