import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "agriyield_final_model.joblib"
METADATA_PATH = MODEL_DIR / "agriyield_metadata.json"
FEATURE_COLUMNS = [
    "area",
    "item",
    "year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Trained model files are missing. From the repository root, first "
            "run `python AgriYield/train_model.py --data data/df_yield_merged.csv`."
        )
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open(encoding="utf-8") as source:
        metadata = json.load(source)
    return model, metadata


st.set_page_config(
    page_title="AgriYield Intelligence",
    page_icon="🌾",
    layout="centered",
)

st.title("AgriYield Intelligence")
st.subheader("Historical crop-yield estimation")
st.write(
    "Estimate yield for crop and weather combinations represented in the "
    "training data. The model learns historical associations; it does not "
    "establish cause and effect or guarantee farm-level results."
)

try:
    model, metadata = load_artifacts()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

options = metadata["input_options"]
areas = options["areas"]
crops = options["crops"]
ranges = options["numeric_ranges"]
if not areas or not crops:
    st.error("The model metadata has no trained areas or crops. Retrain the model.")
    st.stop()

year_range = ranges["year"]
train_years = metadata["experiment"]["training_years"]
year_min = int(year_range["minimum"])
year_max = int(year_range["maximum"])
prediction_year_max = max(year_max, int(max(train_years))) + 10

with st.form("yield_prediction"):
    area = st.selectbox("Country / area", areas)
    crop = st.selectbox("Crop", crops)
    year = st.number_input(
        "Year",
        min_value=year_min,
        max_value=prediction_year_max,
        value=year_max,
        step=1,
    )
    rainfall = st.number_input(
        "Average annual rainfall (mm)",
        min_value=float(ranges["average_rain_fall_mm_per_year"]["minimum"]),
        max_value=float(ranges["average_rain_fall_mm_per_year"]["maximum"]),
        value=float(
            (
                ranges["average_rain_fall_mm_per_year"]["minimum"]
                + ranges["average_rain_fall_mm_per_year"]["maximum"]
            )
            / 2
        ),
    )
    pesticides = st.number_input(
        "Pesticide usage (tonnes)",
        min_value=float(ranges["pesticides_tonnes"]["minimum"]),
        max_value=float(ranges["pesticides_tonnes"]["maximum"]),
        value=float(
            (ranges["pesticides_tonnes"]["minimum"] + ranges["pesticides_tonnes"]["maximum"])
            / 2
        ),
    )
    temperature = st.number_input(
        "Average temperature (°C)",
        min_value=float(ranges["avg_temp"]["minimum"]),
        max_value=float(ranges["avg_temp"]["maximum"]),
        value=float((ranges["avg_temp"]["minimum"] + ranges["avg_temp"]["maximum"]) / 2),
    )
    submitted = st.form_submit_button("Estimate yield")

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "area": area,
                "item": crop,
                "year": int(year),
                "average_rain_fall_mm_per_year": rainfall,
                "pesticides_tonnes": pesticides,
                "avg_temp": temperature,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    prediction = float(model.predict(input_data)[0])
    st.metric("Estimated crop yield", f"{prediction:,.2f} hg/ha")
    if year > year_max:
        st.warning(
            "This year is later than the training period. This is an "
            "extrapolation and may be unreliable."
        )
    st.caption(
        "Historical-data estimate only. It is not a forecast guarantee, "
        "agronomic recommendation, or evidence that an input causes a yield change."
    )

with st.sidebar:
    st.header("Model information")
    st.write(f"Training years: {min(train_years)}–{max(train_years)}")
    st.write(f"Future holdout years: {metadata['experiment']['holdout_years']}")
    st.write(f"Test metrics: {metadata['experiment']['test_metrics']}")
