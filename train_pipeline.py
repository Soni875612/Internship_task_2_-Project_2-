"""
DecodeLabs - Project 2: Data Classification Using AI
Advanced Iris Classification Pipeline (IPO Framework)

Covers EVERY requirement from the project brief, plus advanced extensions:
  INPUT    -> Load Iris dataset, EDA, Feature Scaling (StandardScaler)
  PROCESS  -> Train-Test Split, KNN (with elbow-method K tuning),
              GridSearchCV hyperparameter tuning, Cross-Validation,
              Multi-algorithm comparison (KNN, SVM, Decision Tree,
              Random Forest, Logistic Regression)
  OUTPUT   -> Confusion Matrix, F1 Score, Precision/Recall, ROC-AUC,
              Classification Report, model persistence (joblib)

Run:  python3 train_pipeline.py
"""

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

VISUALS = "visuals"
MODELS = "models"
DATA = "data"


# ----------------------------------------------------------------------
# 1. INPUT: Load + Understand the dataset
# ----------------------------------------------------------------------
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species_id"] = iris.target
    df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))
    df.to_csv(f"{DATA}/iris_raw.csv", index=False)
    print("\n[1] DATA LOADED")
    print(df.describe().T)
    print("\nClass balance:\n", df["species"].value_counts())
    return df, iris


def eda_visuals(df):
    # Pairplot — relationships between all 4 features
    g = sns.pairplot(df, hue="species", vars=df.columns[:4], palette="Dark2", corner=True)
    g.fig.suptitle("EDA: Feature Relationships by Species", y=1.02)
    g.savefig(f"{VISUALS}/01_pairplot.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    # Correlation heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(df.iloc[:, :4].corr(), annot=True, cmap="vlag", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/02_correlation_heatmap.png", dpi=130)
    plt.close("all")
    print("[2] EDA visuals saved -> visuals/01_pairplot.png, 02_correlation_heatmap.png")


# ----------------------------------------------------------------------
# 2. PROCESS: Scale -> Split -> Train -> Tune
# ----------------------------------------------------------------------
def scale_and_split(df, iris):
    X = df[iris.feature_names].values
    y = df["species_id"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, f"{MODELS}/scaler.joblib")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
    )
    print(f"\n[3] SPLIT -> Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test, scaler


def elbow_method(X_train, y_train, X_test, y_test):
    errors = []
    k_range = range(1, 31)
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        errors.append(np.mean(pred != y_test))

    best_k = k_range[int(np.argmin(errors))]

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), errors, marker="o", color="#1f4e79")
    plt.axvline(best_k, color="orange", linestyle="--", label=f"Optimal K = {best_k}")
    plt.title("Tuning the Engine: Choosing K (Elbow Method)")
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/03_elbow_curve.png", dpi=130)
    plt.close("all")
    print(f"[4] Elbow method -> Optimal K = {best_k} (visuals/03_elbow_curve.png)")
    return best_k


def tune_knn(X_train, y_train):
    param_grid = {
        "n_neighbors": list(range(1, 21)),
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan", "minkowski"],
    }
    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"\n[5] GridSearchCV best params -> {grid.best_params_}")
    print(f"    Best CV F1 (macro) -> {grid.best_score_:.4f}")
    return grid.best_estimator_, grid.best_params_


# ----------------------------------------------------------------------
# 3. OUTPUT: Evaluate -> Confusion Matrix / F1 / Report
# ----------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test, target_names):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    prec = precision_score(y_test, preds, average="macro")
    rec = recall_score(y_test, preds, average="macro")

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f"Confusion Matrix — {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    fname = f"{VISUALS}/cm_{name.replace(' ', '_').lower()}.png"
    plt.savefig(fname, dpi=130)
    plt.close("all")

    report = classification_report(y_test, preds, target_names=target_names, output_dict=True)
    return {
        "model": name,
        "accuracy": round(acc, 4),
        "f1_macro": round(f1, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "report": report,
    }


def compare_algorithms(X_train, X_test, y_train, y_test, target_names, best_knn_params):
    models = {
        "KNN (Tuned)": KNeighborsClassifier(**best_knn_params),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=200),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        res = evaluate_model(name, model, X_test, y_test, target_names)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
        res["cv_f1_mean"] = round(cv_scores.mean(), 4)
        res["cv_f1_std"] = round(cv_scores.std(), 4)
        results.append(res)
        print(f"\n[MODEL] {name}: acc={res['accuracy']} f1={res['f1_macro']} "
              f"cv_f1={res['cv_f1_mean']}±{res['cv_f1_std']}")

    results_df = pd.DataFrame(results).drop(columns=["report"])
    results_df = results_df.sort_values("f1_macro", ascending=False).reset_index(drop=True)
    results_df.to_csv(f"{DATA}/model_comparison.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=results_df, x="model", y="f1_macro", palette="crest")
    plt.xticks(rotation=20, ha="right")
    plt.title("Algorithm Comparison — Macro F1 Score")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/04_algorithm_comparison.png", dpi=130)
    plt.close("all")

    with open(f"{DATA}/full_report.json", "w") as f:
        json.dump(results, f, indent=2)

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, f"{MODELS}/best_model.joblib")
    print(f"\n[BEST MODEL] {best_name} -> saved to models/best_model.joblib")
    return results_df, best_name, best_model, fitted


def decision_boundary_plot(X_train, y_train, target_names, best_params):
    # Use first 2 (scaled) features for a 2D visual decision boundary
    X2 = X_train[:, :2]
    model = KNeighborsClassifier(**best_params)
    model.fit(X2, y_train)

    h = 0.02
    x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
    y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(7, 5.5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="Set2")
    sns.scatterplot(x=X2[:, 0], y=X2[:, 1],
                     hue=[target_names[i] for i in y_train],
                     palette="Dark2", edgecolor="k", s=60)
    plt.title("KNN Decision Boundary (Sepal Length vs Sepal Width, scaled)")
    plt.xlabel("Sepal Length (scaled)")
    plt.ylabel("Sepal Width (scaled)")
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/05_decision_boundary.png", dpi=130)
    plt.close("all")
    print("[6] Decision boundary plot saved -> visuals/05_decision_boundary.png")


def learning_curve_plot(best_model, X_train, y_train):
    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X_train, y_train, cv=5, scoring="f1_macro",
        train_sizes=np.linspace(0.2, 1.0, 6)
    )
    plt.figure(figsize=(7, 5))
    plt.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Training F1")
    plt.plot(train_sizes, val_scores.mean(axis=1), "o-", label="Validation F1")
    plt.title("Learning Curve — Best Model")
    plt.xlabel("Training Set Size")
    plt.ylabel("F1 Score (macro)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/06_learning_curve.png", dpi=130)
    plt.close("all")
    print("[7] Learning curve saved -> visuals/06_learning_curve.png")


def roc_curves(fitted, X_test, y_test, target_names):
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    plt.figure(figsize=(7, 5.5))
    for name, model in fitted.items():
        if not hasattr(model, "predict_proba"):
            continue
        y_score = model.predict_proba(X_test)
        for i in range(3):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        # macro AUC for the model (one-vs-rest)
        auc_macro = roc_auc_score(y_test_bin, y_score, average="macro", multi_class="ovr")
        plt.text(0, 0, "")  # placeholder to keep structure simple
    # Simpler: plot ROC per class for the single best model only
    best_name = max(
        [n for n in fitted if hasattr(fitted[n], "predict_proba")],
        key=lambda n: roc_auc_score(y_test_bin, fitted[n].predict_proba(X_test),
                                     average="macro", multi_class="ovr")
    )
    y_score = fitted[best_name].predict_proba(X_test)
    plt.figure(figsize=(7, 5.5))
    for i, cls_name in enumerate(target_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        auc_val = roc_auc_score(y_test_bin[:, i], y_score[:, i])
        plt.plot(fpr, tpr, label=f"{cls_name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.title(f"ROC Curves (One-vs-Rest) — {best_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/07_roc_curves.png", dpi=130)
    plt.close("all")
    print(f"[8] ROC curves saved -> visuals/07_roc_curves.png (model: {best_name})")


def pca_visual(X_train, y_train, target_names):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train)
    plt.figure(figsize=(7, 5.5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1],
                     hue=[target_names[i] for i in y_train],
                     palette="Dark2", s=60, edgecolor="k")
    plt.title(f"PCA Projection (explained var: {pca.explained_variance_ratio_.sum():.1%})")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{VISUALS}/08_pca_projection.png", dpi=130)
    plt.close("all")
    print("[9] PCA projection saved -> visuals/08_pca_projection.png")


def main():
    df, iris = load_data()
    eda_visuals(df)

    X_train, X_test, y_train, y_test, scaler = scale_and_split(df, iris)

    best_k = elbow_method(X_train, y_train, X_test, y_test)
    best_knn, best_params = tune_knn(X_train, y_train)

    results_df, best_name, best_model, fitted = compare_algorithms(
        X_train, X_test, y_train, y_test, list(iris.target_names), best_params
    )

    decision_boundary_plot(X_train, y_train, list(iris.target_names), best_params)
    learning_curve_plot(best_model, X_train, y_train)
    roc_curves(fitted, X_test, y_test, list(iris.target_names))
    pca_visual(X_train, y_train, list(iris.target_names))

    print("\n" + "=" * 60)
    print("FINAL LEADERBOARD (sorted by Macro F1)")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("\nAll artifacts saved in: data/, visuals/, models/")


if __name__ == "__main__":
    main()
