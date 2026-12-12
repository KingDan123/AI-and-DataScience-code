import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AgriYield Intelligence",
    page_icon="🌾",
    layout="centered"
)

# --- LOAD MODEL & DATA OPTIONS ---
@st.cache_resource
def load_model():
    model_path = Path("models/agriyield_final_model.joblib")
    if not model_path.exists():
        return None
    return joblib.load(model_path)

@st.cache_data
def load_options():
    data_candidates = [
        Path("data/yield_df.csv"),
        Path("data/df_yield_merged.csv"),
        Path("yield_df.csv"),
        Path("df_yield_merged.csv"),
    ]
    data_path = next((p for p in data_candidates if p.exists()), None)
    
    if data_path:
        df = pd.read_csv(data_path)
        areas = sorted(df["Area"].dropna().unique().tolist())
        items = sorted(df["Item"].dropna().unique().tolist())
        return areas, items
    
    # Fallback lists if dataset isn't immediately found in app directory
    return ["Albania", "Australia", "Brazil", "India", "Kenya", "USA"], ["Maize", "Potatoes", "Rice, paddy", "Soybeans", "Wheat"]

model = load_model()
area_options, crop_options = load_options()

# --- UI HEADER ---
st.title("🌾 AgriYield Intelligence")
st.subheader("Global Crop Yield Prediction System")
st.markdown("Enter the agricultural and environmental parameters below to estimate expected crop yield (`hg/ha`).")

if model is None:
    st.error("⚠️ Trained model not found at `models/agriyield_final_model.joblib`. Please run your training notebook first to generate and save the model.")
else:
    # --- INPUT FORM ---
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            area = st.selectbox("Country / Area", options=area_options)
            item = st.selectbox("Crop Type", options=crop_options)
            year = st.number_input("Year", min_value=1950, max_value=2100, value=2026, step=1)
            
        with col2:
            rainfall = st.number_input("Average Annual Rainfall (mm)", min_value=0.0, value=1200.0, step=50.0)
            pesticides = st.number_input("Pesticide Usage (tonnes)", min_value=0.0, value=150.0, step=10.0)
            temperature = st.number_input("Average Temperature (°C)", value=25.0, step=0.5)
            
        submit_button = st.form_submit_button(label="Predict Yield")

    # --- PREDICTION LOGIC ---
    if submit_button:
        input_data = pd.DataFrame([{
            "Area": area,
            "Item": item,
            "Year": year,
            "average_rain_fall_mm_per_year": rainfall,
            "pesticides_tonnes": pesticides,
            "avg_temp": temperature
        }])
        
        try:
            prediction = model.predict(input_data)[0]
            
            st.divider()
            st.metric(
                label="Estimated Crop Yield",
                value=f"{prediction:,.2f} hg/ha"
            )
            
            st.caption(
                "💡 **Note:** This estimate is derived from historical patterns learned by the model "
                "and serves as a decision-support tool rather than a performance guarantee."
            )
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

# --- SIDEBAR INFO ---
with st.sidebar:
    st.header("About")
    st.markdown(
        "This application uses a production-ready machine learning pipeline "
        "trained on global agricultural statistics to estimate crop yield based on "
        "environmental factors."
    )
    st.info("Ensure `models/agriyield_final_model.joblib` is placed in your project directory before launching.")