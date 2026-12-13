import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AgriYield Clustering Analysis",
    page_icon="🌾",
    layout="wide"
)

# --- LOAD DATASET ---
@st.cache_data
def load_data():
    data_candidates = [
        ROOT / "data" / "yield_df.csv",
        ROOT / "data" / "df_yield_merged.csv",
        ROOT / "yield_df.csv",
        ROOT / "df_yield_merged.csv",
    ]
    data_path = next((p for p in data_candidates if p.exists()), None)
    if data_path:
        return pd.read_csv(data_path)
    return None

df = load_data()

# --- UI HEADER ---
st.title("📊 AgriYield Unsupervised Clustering & Analysis")
st.markdown("Group countries, crops, and environmental conditions using **K-Means Clustering** and visualize patterns with **PCA dimensionality reduction**.")

if df is None:
    st.error("⚠️ Dataset not found. Please ensure `yield_df.csv` or `df_yield_merged.csv` is placed in your project folder.")
else:
    # --- SIDEBAR CONFIGURATION ---
    st.sidebar.header("Clustering Configuration")
    
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    
    default_features = [c for c in ["average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp", "hg/ha_yield"] if c in numeric_cols]
    if not default_features:
        default_features = numeric_cols[:min(4, len(numeric_cols))]
        
    selected_features = st.sidebar.multiselect(
        "Select Features for Clustering",
        options=numeric_cols,
        default=default_features
    )
    
    n_clusters = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=8, value=4)
    
    if len(selected_features) < 2:
        st.warning("⚠️️ Please select at least **2 features** from the sidebar to perform meaningful clustering.")
    else:
        # --- MODEL PIPELINE & COMPUTATION ---
        clean_df = df.dropna(subset=selected_features).copy()
        if len(clean_df) < n_clusters:
            st.error(
                f"At least {n_clusters} complete rows are required for "
                "the selected number of clusters."
            )
            st.stop()

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(clean_df[selected_features])
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clean_df["Cluster"] = kmeans.fit_predict(scaled_data)
        
        # --- DASHBOARD LAYOUT ---
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Cluster Profiles (Means)")
            cluster_summary = clean_df.groupby("Cluster")[selected_features].mean().reset_index()
            # Updated from use_container_width=True to width="stretch"
            st.dataframe(cluster_summary.set_index("Cluster"), width="stretch")
            
            st.metric("Total Samples Analyzed", f"{len(clean_df):,}")
            
        with col2:
            st.subheader("PCA Cluster Projection (2D)")
            
            pca = PCA(n_components=2)
            pca_coords = pca.fit_transform(scaled_data)
            
            clean_df["PCA1"] = pca_coords[:, 0]
            clean_df["PCA2"] = pca_coords[:, 1]
            
            hover_columns = [c for c in ["Area", "Item", "Year"] if c in clean_df.columns] + selected_features
            
            fig = px.scatter(
                clean_df,
                x="PCA1",
                y="PCA2",
                color=clean_df["Cluster"].astype(str),
                hover_data=hover_columns,
                title="K-Means Clusters Visualized via PCA",
                template="plotly_white",
                labels={"color": "Cluster"}
            )
            # Updated from use_container_width=True to width="stretch" for Plotly charts
            st.plotly_chart(fig, width="stretch")
            
        st.divider()
        
        # --- INSPECT CLUSTER DATA ---
        st.subheader("🔍 Explore Cluster Records")
        selected_cluster = st.selectbox("Select a Cluster to Inspect:", options=sorted(clean_df["Cluster"].unique()))
        
        filtered_cluster_df = clean_df[clean_df["Cluster"] == selected_cluster]
        st.write(f"Showing records belonging to **Cluster {selected_cluster}** (Total: {len(filtered_cluster_df):,})")
        # Updated from use_container_width=True to width="stretch"
        st.dataframe(filtered_cluster_df.head(100), width="stretch")