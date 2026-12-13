import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import pickle
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import sklearn
import streamlit as st
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

load_dotenv()

st.set_page_config(page_title="NASA Asteroid Hazard Tracker", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "cleaned_asteroids.csv"
MODEL_PATH = "asteroid_model.pkl"
LUNAR_DISTANCE_KM = 384_400.0
NEOWS_FEED_URL = "https://api.nasa.gov/neo/rest/v1/feed"


def build_fallback_model(df: pd.DataFrame, prev_bundle: dict | None = None) -> dict:
    num_cols = [
        "diameter_min_m",
        "diameter_max_m",
        "diameter_mid_m",
        "diameter_uncertainty_m",
        "miss_km",
        "lunar_distances",
        "speed_kmh",
        "absolute_magnitude_h",
    ]
    cat_cols = ["orbiting_body", "approach_month"]
    X = df[num_cols + cat_cols].copy()
    y = df["hazardous"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=80,
                    max_depth=3,
                    learning_rate=0.05,
                    reg_lambda=2.0,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    tr_preds = pipeline.predict(X_train)
    tr_acc = float(accuracy_score(y_train, tr_preds))
    te_acc = float(accuracy_score(y_test, preds))
    te_f1 = float(f1_score(y_test, preds, zero_division=0))
    comp_table = (prev_bundle or {}).get("comparison_table") or [
        {
            "Model": "XGBoost",
            "Train_Accuracy": round(tr_acc, 4),
            "Test_Accuracy": round(te_acc, 4),
            "Test_F1": round(te_f1, 4),
            "CV_F1": round(te_f1, 4),
            "Overfit_Gap": round(tr_acc - te_acc, 4),
            "Generalization_Score": round(te_f1 - 0.5 * max(0.0, tr_acc - te_acc), 4),
        }
    ]
    return {
        "pipeline": pipeline,
        "model_name": "XGBoost",
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "features": num_cols + cat_cols,
        "metrics": {
            "test_accuracy": te_acc,
            "test_f1": te_f1,
        },
        "comparison_table": comp_table,
        "sklearn_version": sklearn.__version__,
    }


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_bundle(df: pd.DataFrame) -> dict:
    prev_bundle = None
    try:
        with open(MODEL_PATH, "rb") as f:
            prev_bundle = pickle.load(f)
        if prev_bundle.get("sklearn_version") == sklearn.__version__:
            return prev_bundle
    except Exception:
        pass
    return build_fallback_model(df, prev_bundle=prev_bundle)


def get_nasa_api_key() -> str:
    env_key = os.getenv("NASA_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets.get("NASA_API_KEY", "DEMO_KEY")
    except Exception:
        return "DEMO_KEY"


def fetch_neows_range(start_dt: date, end_dt: date) -> pd.DataFrame:
    api_key = get_nasa_api_key()
    rows = []
    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=6), end_dt)
        resp = requests.get(
            NEOWS_FEED_URL,
            params={
                "start_date": cur.isoformat(),
                "end_date": chunk_end.isoformat(),
                "api_key": api_key,
            },
            timeout=20,
        )
        resp.raise_for_status()
        for dt_str, objects in resp.json().get("near_earth_objects", {}).items():
            for obj in objects:
                diam = obj["estimated_diameter"]["meters"]
                ca = obj["close_approach_data"][0]
                d_min = float(diam["estimated_diameter_min"])
                d_max = float(diam["estimated_diameter_max"])
                miss_km = float(ca["miss_distance"]["kilometers"])
                rows.append(
                    {
                        "id": obj["id"],
                        "name": obj["name"],
                        "date": dt_str,
                        "diameter_min_m": d_min,
                        "diameter_max_m": d_max,
                        "diameter_mid_m": (d_min + d_max) / 2.0,
                        "diameter_uncertainty_m": d_max - d_min,
                        "miss_km": miss_km,
                        "lunar_distances": miss_km / LUNAR_DISTANCE_KM,
                        "speed_kmh": float(ca["relative_velocity"]["kilometers_per_hour"]),
                        "absolute_magnitude_h": float(obj.get("absolute_magnitude_h", 22.0)),
                        "orbiting_body": ca.get("orbiting_body", "Earth"),
                        "approach_month": dt_str[:7],
                        "hazardous": int(bool(obj["is_potentially_hazardous_asteroid"])),
                    }
                )
        cur = chunk_end + timedelta(days=1)
    return pd.DataFrame(rows)


df = load_data()
bundle = load_bundle(df)
pipeline = bundle["pipeline"]
metrics = bundle.get("metrics", {})

st.title("NASA Near-Earth Asteroid Hazard Tracker")
st.caption(
    "Near-Earth Object close approaches from the official NASA NeoWs API. "
    "Hazardous status reflects size and orbital proximity thresholds rather than an impact prediction."
)

with st.sidebar:
    st.header("Dashboard Controls")
    only_hazardous = st.checkbox("Show only Potentially Hazardous Asteroids", value=False)
    active_raw = st.session_state.get("live_df", df).copy()
    max_ld_ceil = float(np.ceil(max(10.0, active_raw["lunar_distances"].max())))
    max_lunar = st.slider(
        "Max Distance (Lunar Distances)",
        min_value=1.0,
        max_value=max_ld_ceil,
        value=max_ld_ceil,
        step=5.0,
    )
    use_log_x = st.checkbox("Use Log Scale for Diameter Axis", value=True)
    st.divider()
    st.subheader("Selected Generalized Model")
    st.write(f"Model: {bundle.get('model_name', 'XGBoost')}")
    if "test_accuracy" in metrics:
        st.write(f"Test Accuracy: {metrics['test_accuracy']:.3f}")
    if "test_f1" in metrics:
        st.write(f"Test F1 Score: {metrics['test_f1']:.3f}")

    st.divider()
    st.subheader("Live NASA NeoWs Fetch")
    live_start = st.date_input("Start Date", value=date(2026, 10, 12))
    live_end = st.date_input("End Date", value=date(2026, 10, 25))
    c_fetch, c_reset = st.columns(2)
    if c_fetch.button("Fetch Range", type="primary", use_container_width=True):
        if live_end < live_start:
            st.error("End date must be on or after start date.")
        elif (live_end - live_start).days > 56:
            st.error("Select a window of 56 days or less for live API queries.")
        else:
            try:
                live_df = fetch_neows_range(live_start, live_end)
                if not live_df.empty:
                    st.session_state["live_df"] = live_df
                    st.rerun()
                else:
                    st.info("No objects returned for this date range.")
            except Exception as exc:
                st.error(f"NASA NeoWs API error: {exc}")
    if c_reset.button("Reset Cache", use_container_width=True):
        st.session_state.pop("live_df", None)
        st.rerun()

filtered_df = active_raw[active_raw["lunar_distances"] <= max_lunar].copy()
if only_hazardous:
    filtered_df = filtered_df[filtered_df["hazardous"] == 1]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Tracked Objects", f"{len(filtered_df):,}")
k2.metric("Hazardous Objects", f"{int(filtered_df['hazardous'].sum()):,}")
k3.metric("Closest Pass", f"{filtered_df['lunar_distances'].min():.2f} LD" if len(filtered_df) else "N/A")
k4.metric("Largest Diameter", f"{filtered_df['diameter_max_m'].max():,.0f} m" if len(filtered_df) else "N/A")

tab_explore, tab_predict, tab_bench = st.tabs(
    ["Close-Approach Explorer", "Hazard Predictor", "Model Generalization Benchmark"]
)

with tab_explore:
    st.subheader("Miss Distance vs Estimated Diameter (Min-Max Uncertainty)")
    if not filtered_df.empty:
        fig = go.Figure()
        for haz_val, label, color in [
            (0, "Non-Hazardous", "#38bdf8"),
            (1, "Potentially Hazardous", "#f43f5e"),
        ]:
            sub = filtered_df[filtered_df["hazardous"] == haz_val]
            if sub.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=sub["diameter_mid_m"],
                    y=sub["lunar_distances"],
                    mode="markers",
                    name=label,
                    text=sub["name"],
                    customdata=np.stack(
                        [sub["diameter_min_m"], sub["diameter_max_m"], sub["speed_kmh"], sub["date"]],
                        axis=-1,
                    ),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=sub["diameter_max_m"] - sub["diameter_mid_m"],
                        arrayminus=sub["diameter_mid_m"] - sub["diameter_min_m"],
                        thickness=1.2,
                        width=3,
                    ),
                    marker=dict(size=9, color=color, opacity=0.85),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Approach Date: %{customdata[3]}<br>"
                        "Diameter Range: %{customdata[0]:,.1f} m to %{customdata[1]:,.1f} m<br>"
                        "Miss Distance: %{y:.2f} Lunar Distances<br>"
                        "Speed: %{customdata[2]:,.0f} km/h<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.55)",
            xaxis_title="Estimated Diameter (meters, with min-max bounds)",
            yaxis_title="Miss Distance (Lunar Distances, 1 LD = 384,400 km)",
            xaxis_type="log" if use_log_x else "linear",
            height=460,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sorted Asteroid Close-Approach Table")
    display_cols = [
        "name",
        "date",
        "diameter_min_m",
        "diameter_max_m",
        "miss_km",
        "lunar_distances",
        "speed_kmh",
        "absolute_magnitude_h",
        "hazardous",
    ]
    table_df = (
        filtered_df.sort_values("diameter_max_m", ascending=False)[display_cols]
        .round({"diameter_min_m": 1, "diameter_max_m": 1, "miss_km": 0, "lunar_distances": 2, "speed_kmh": 0, "absolute_magnitude_h": 2})
        .rename(
            columns={
                "name": "Asteroid Name",
                "date": "Approach Date",
                "diameter_min_m": "Min Diameter (m)",
                "diameter_max_m": "Max Diameter (m)",
                "miss_km": "Miss Distance (km)",
                "lunar_distances": "Lunar Distances (LD)",
                "speed_kmh": "Speed (km/h)",
                "absolute_magnitude_h": "Magnitude (H)",
                "hazardous": "Hazardous Flag",
            }
        )
    )
    st.dataframe(table_df, use_container_width=True, height=320)

with tab_predict:
    st.subheader("Predict Potentially Hazardous Classification")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            d_min_in = st.number_input("Min Diameter (m)", min_value=0.1, value=120.0, step=10.0)
            d_max_in = st.number_input("Max Diameter (m)", min_value=0.1, value=270.0, step=10.0)
            h_mag_in = st.number_input("Absolute Magnitude (H)", min_value=10.0, max_value=35.0, value=21.2, step=0.1)
        with c2:
            miss_km_in = st.number_input("Miss Distance (km)", min_value=1000.0, value=4_500_000.0, step=100_000.0)
            speed_in = st.number_input("Relative Speed (km/h)", min_value=1000.0, value=45_000.0, step=1000.0)
        with c3:
            orbit_in = st.selectbox("Orbiting Body", options=sorted(df["orbiting_body"].dropna().unique().tolist()))
            month_in = st.selectbox("Approach Month", options=sorted(df["approach_month"].dropna().unique().tolist()))

        if st.button("Predict Hazard Status", type="primary"):
            d_max_eff = max(d_max_in, d_min_in)
            input_row = pd.DataFrame(
                [
                    {
                        "diameter_min_m": d_min_in,
                        "diameter_max_m": d_max_eff,
                        "diameter_mid_m": (d_min_in + d_max_eff) / 2.0,
                        "diameter_uncertainty_m": d_max_eff - d_min_in,
                        "miss_km": miss_km_in,
                        "lunar_distances": miss_km_in / LUNAR_DISTANCE_KM,
                        "speed_kmh": speed_in,
                        "absolute_magnitude_h": h_mag_in,
                        "orbiting_body": orbit_in,
                        "approach_month": month_in,
                    }
                ]
            )
            pred = int(pipeline.predict(input_row)[0])
            prob = float(pipeline.predict_proba(input_row)[0][1]) if hasattr(pipeline, "predict_proba") else float(pred)
            ld_val = miss_km_in / LUNAR_DISTANCE_KM
            label_text = "Potentially Hazardous Asteroid" if pred == 1 else "Non-Hazardous Asteroid"
            st.success(f"Prediction: {label_text} | Probability: {prob:.1%} | Distance: {ld_val:.2f} Lunar Distances")

with tab_bench:
    st.subheader("Supervised Classification Pipeline Benchmark")
    comp = bundle.get("comparison_table", [])
    if comp:
        comp_df = pd.DataFrame(comp)
        fig_b = px.bar(
            comp_df.sort_values("Generalization_Score"),
            x="Generalization_Score",
            y="Model",
            orientation="h",
            color="Test_F1",
            color_continuous_scale="Tealgrn",
        )
        fig_b.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.55)",
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_b, use_container_width=True)
        st.dataframe(comp_df, use_container_width=True)
