"""
DecodeLabs - Project 2
Quick CLI predictor — for terminal-based live testing without the web UI.

Usage:
    python3 predict_cli.py 5.1 3.5 1.4 0.2
    (sepal_length sepal_width petal_length petal_width, in cm)
"""

import sys
import os
import joblib
import numpy as np
from sklearn.datasets import load_iris

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.joblib")


def main():
    if len(sys.argv) != 5:
        print("Usage: python3 predict_cli.py <sepal_length> <sepal_width> <petal_length> <petal_width>")
        print("Example: python3 predict_cli.py 6.3 3.3 6.0 2.5")
        sys.exit(1)

    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        print("Model not found. Run `python3 train_pipeline.py` first.")
        sys.exit(1)

    values = list(map(float, sys.argv[1:5]))
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    target_names = load_iris().target_names

    sample = np.array([values])
    sample_scaled = scaler.transform(sample)
    pred = model.predict(sample_scaled)[0]

    print(f"\nInput: sepal_length={values[0]}, sepal_width={values[1]}, "
          f"petal_length={values[2]}, petal_width={values[3]}")
    print(f"Predicted species -> {target_names[pred].upper()}")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(sample_scaled)[0]
        print("\nConfidence:")
        for name, p in zip(target_names, proba):
            print(f"  {name:<12} {p * 100:5.1f}%")


if __name__ == "__main__":
    main()
