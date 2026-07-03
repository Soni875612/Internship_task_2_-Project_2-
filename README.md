# Project 2 — Data Classification Using AI (Advanced Build)
**DecodeLabs Industrial Training Kit · Batch 2026**

A complete, working, supervised-learning classification system built on the
Iris benchmark (150 samples, 3 classes, 4 features), going beyond the base
brief with multi-algorithm comparison, hyperparameter tuning, full evaluation
metrics, and a **live interactive web app**.

---

## What's inside

```
iris_project/
├── train_pipeline.py     # Full ML pipeline (run this first)
├── predict_cli.py        # Terminal-based live single-sample predictor
├── app/app.py            # LIVE Streamlit web app (real-time prediction UI)
├── requirements.txt
├── data/                  # Generated: raw CSV, model comparison table, full report
├── models/                # Generated: trained model + scaler (joblib)
└── visuals/               # Generated: 10+ charts (EDA, elbow, ROC, PCA, etc.)
```

## Base brief — fully covered

| Requirement (from PDF) | Where it's implemented |
|---|---|
| Load and understand a dataset | `load_data()` — full EDA, stats, class balance |
| Split data into training and testing sets | `scale_and_split()` — stratified 80/20 split, shuffled |
| Apply a simple classification algorithm | KNN (`KNeighborsClassifier`), as specified in the brief's own IPO diagram |
| Feature scaling | `StandardScaler` (mean=0, var=1) — exactly as shown in "The Gatekeeper Rule" slide |
| Confusion Matrix / F1 Score | `evaluate_model()` — full confusion matrix heatmaps + classification report per model |

## Advanced extensions (beyond the brief)

1. **Elbow method** to find the optimal K (avoids the K=1 overfit / K=100 underfit traps shown in the deck).
2. **GridSearchCV** hyperparameter tuning across K, distance metric, and weighting scheme, with 5-fold cross-validation.
3. **5-algorithm comparison**: KNN, SVM (RBF kernel), Decision Tree, Random Forest, Logistic Regression — ranked by macro F1, with per-model confusion matrices.
4. **ROC curves + AUC** (one-vs-rest) for the best model.
5. **Learning curves** to diagnose under/overfitting as training size grows.
6. **PCA projection** for 2D visual separability check.
7. **Live decision boundary plot**.
8. **Model persistence** via `joblib` — the trained model and scaler are saved and reused, not retrained every time.
9. **A real, running Streamlit web app** with:
   - Live sliders → instant prediction + confidence bar chart
   - A visual "where does your sample land" scatterplot
   - A tab showing every generated chart + the leaderboard table
   - CSV batch upload → classify many samples at once → download results
10. **CLI predictor** for quick terminal testing without the web UI.

## How to run

```bash
pip install -r requirements.txt

# 1. Run the full training + evaluation pipeline (generates all visuals, models, reports)
python3 train_pipeline.py

# 2. Try a quick terminal prediction
python3 predict_cli.py 6.3 3.3 6.0 2.5

# 3. Launch the live web app
streamlit run app/app.py
```

The web app was tested and confirmed running locally (HTTP 200) before packaging — every tab, slider, and upload control is wired to the real trained model, not placeholder text.

## Results snapshot (your numbers may vary slightly by random seed)

| Model | Accuracy | F1 (macro) | CV F1 (mean ± std) |
|---|---|---|---|
| KNN (Tuned) | 0.967 | 0.967 | 0.975 ± 0.034 |
| SVM (RBF) | 0.967 | 0.967 | 0.966 ± 0.032 |
| Logistic Regression | 0.933 | 0.933 | 0.958 ± 0.027 |
| Random Forest | 0.933 | 0.933 | 0.950 ± 0.017 |
| Decision Tree | 0.933 | 0.933 | 0.941 ± 0.021 |

## Honest note

This is the Iris dataset — 150 rows, linearly near-separable, the standard
"hello world" of classification. Getting 93–97% accuracy here is expected
and not a sign of a uniquely powerful model; the value of this build is in
the **completeness of the pipeline and tooling** (tuning, comparison,
live serving), not in the difficulty of the underlying classification
problem. Don't present the accuracy numbers themselves as the impressive
part — present the engineering around them.
