"""
DecodeLabs - Project 2: Data Classification Using AI
LIVE Interactive Prediction App (Streamlit)

Run with:
    streamlit run app/app.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.joblib")

st.set_page_config(page_title="DecodeLabs | Iris AI Classifier", page_icon="🌸", layout="wide")

# ---------------------------------------------------------------
# Load (or train on the fly if artifacts missing) model + scaler
# ---------------------------------------------------------------
@st.cache_resource
def load_assets():
    iris = load_iris()
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    else:
        X, y = iris.data, iris.target
        scaler = StandardScaler().fit(X)
        X_scaled = scaler.transform(X)
        X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        model = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(X_train, y_train)
    return iris, model, scaler


iris, model, scaler = load_assets()
target_names = iris.target_names
feature_names = iris.feature_names

st.title("🌸 DecodeLabs — Live AI Data Classifier")
st.caption("Project 2: Data Classification Using AI · Supervised Learning · KNN Pipeline")

tab1, tab2, tab3 = st.tabs(["🔮 Live Prediction", "📊 Model Insights", "🧪 Batch Classification"])

# ---------------------------------------------------------------
# TAB 1 — Live single-sample prediction
# ---------------------------------------------------------------
with tab1:
    st.subheader("Adjust the measurements and watch the AI classify it instantly")

    col1, col2 = st.columns([1, 1.3])

    with col1:
        sl = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
        sw = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
        pl = st.slider("Petal Length (cm)", 1.0, 7.0, 4.3, 0.1)
        pw = st.slider("Petal Width (cm)", 0.1, 2.6, 1.3, 0.1)

        sample = np.array([[sl, sw, pl, pw]])
        sample_scaled = scaler.transform(sample)

        pred_id = model.predict(sample_scaled)[0]
        pred_name = target_names[pred_id]

        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(sample_scaled)[0]

        st.markdown("### Prediction")
        st.success(f"**Species: {pred_name.upper()}**")

        if proba is not None:
            proba_df = pd.DataFrame({"species": target_names, "confidence": proba})
            st.bar_chart(proba_df.set_index("species"))

    with col2:
        fig, ax = plt.subplots(figsize=(6, 5))
        df_full = pd.DataFrame(iris.data, columns=feature_names)
        df_full["species"] = [target_names[i] for i in iris.target]
        sns.scatterplot(data=df_full, x="petal length (cm)", y="petal width (cm)",
                         hue="species", palette="Dark2", ax=ax, s=55, edgecolor="k")
        ax.scatter(pl, pw, color="red", s=220, marker="*", label="Your Input", zorder=5)
        ax.legend()
        ax.set_title("Where your sample lands vs. real Iris data")
        st.pyplot(fig)

# ---------------------------------------------------------------
# TAB 2 — Model insights (precomputed visuals from train_pipeline.py)
# ---------------------------------------------------------------
with tab2:
    st.subheader("Pipeline Artifacts")
    visuals_dir = os.path.join(BASE_DIR, "visuals")
    captions = {
        "01_pairplot.png": "EDA — Pairwise Feature Relationships",
        "02_correlation_heatmap.png": "Feature Correlation Heatmap",
        "03_elbow_curve.png": "Elbow Method — Optimal K",
        "04_algorithm_comparison.png": "Algorithm Comparison (Macro F1)",
        "05_decision_boundary.png": "KNN Decision Boundary",
        "06_learning_curve.png": "Learning Curve",
        "07_roc_curves.png": "ROC Curves (One-vs-Rest)",
        "08_pca_projection.png": "PCA Projection",
    }
    if os.path.isdir(visuals_dir) and os.listdir(visuals_dir):
        cols = st.columns(2)
        for i, (fname, caption) in enumerate(captions.items()):
            fpath = os.path.join(visuals_dir, fname)
            if os.path.exists(fpath):
                with cols[i % 2]:
                    st.image(fpath, caption=caption, use_container_width=True)
    else:
        st.warning("Run `python3 train_pipeline.py` first to generate model insight visuals.")

    comparison_csv = os.path.join(BASE_DIR, "data", "model_comparison.csv")
    if os.path.exists(comparison_csv):
        st.subheader("Algorithm Leaderboard")
        st.dataframe(pd.read_csv(comparison_csv), use_container_width=True)

# ---------------------------------------------------------------
# TAB 3 — Batch classification via CSV upload
# ---------------------------------------------------------------
with tab3:
    st.subheader("Upload a CSV to classify multiple flowers at once")
    st.caption("Required columns: sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in feature_names if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X_batch = scaler.transform(batch_df[feature_names].values)
            preds = model.predict(X_batch)
            batch_df["predicted_species"] = [target_names[p] for p in preds]
            st.success(f"Classified {len(batch_df)} samples.")
            st.dataframe(batch_df, use_container_width=True)
            st.download_button(
                "Download Results CSV",
                batch_df.to_csv(index=False),
                file_name="classified_results.csv",
                mime="text/csv",
            )
    else:
        st.info("No file uploaded — try the sample dataset below.")
        sample_df = pd.DataFrame(iris.data, columns=feature_names).sample(10, random_state=1)
        st.dataframe(sample_df, use_container_width=True)
        st.download_button(
            "Download Sample CSV to Test",
            sample_df.to_csv(index=False),
            file_name="sample_iris_input.csv",
            mime="text/csv",
        )

st.divider()
st.caption("Built for DecodeLabs Industrial Training Kit — Batch 2026 | Project 2: Data Classification Using AI")
