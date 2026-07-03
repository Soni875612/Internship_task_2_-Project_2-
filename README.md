## 🌸 Iris Species Classification using Machine Learning

An end-to-end supervised machine learning pipeline that classifies Iris flowers into three species — Setosa, Versicolor, and Virginica — based on their sepal and petal measurements. Built as Project 2 of the DecodeLabs Industrial Training Program.

The project includes a complete training pipeline, comparison of five ML algorithms, hyperparameter tuning, and a live interactive Streamlit web application for real-time and batch predictions.


## 📌 Project Overview

DatasetIris Flower Dataset (150 samples, 4 features, 3 classes)Problem TypeMulti-class Classification (Supervised Learning)Final ModelK-Nearest Neighbors (Tuned)Test Accuracy96.67%Macro F1 Score0.9666Cross-Validation F10.9747 ± 0.0338


## 🧠 Approach — IPO Framework

## 1. Input


Loaded the Iris dataset (Sepal Length, Sepal Width, Petal Length, Petal Width)
Applied StandardScaler for feature scaling — essential for KNN, a distance-based algorithm, to prevent features with larger numeric ranges from dominating the distance calculation


## 2. Process


Performed an 80–20 train-test split with shuffling to eliminate order bias
Trained and compared 5 classification algorithms: KNN, SVM (RBF), Decision Tree, Random Forest, and Logistic Regression
Used the Elbow Method to identify the optimal K
Performed hyperparameter tuning using GridSearchCV with 5-fold cross-validation (K value, distance metric, weighting scheme)


## 3. Output


Generated Confusion Matrices, Classification Reports, ROC Curves, PCA Projections, and Learning Curves for every model
Selected the final model based on Macro F1 Score and cross-validation stability



## 📊 Model Comparison

ModelAccuracyMacro F1CV F1 MeanCV F1 StdKNN (Tuned) ⭐0.96670.96660.97470.0338SVM (RBF)0.96670.96660.96630.0316Random Forest0.93330.93330.94960.0171Logistic Regression0.93330.93330.95800.0268Decision Tree0.93330.93330.94130.0207

Best Parameters (KNN): K=17, metric=euclidean, weights=distance


KNN was selected as the final model — while it tied with SVM on test accuracy, it achieved the highest and most consistent cross-validation F1 score.



Accuracy alone was avoided as the primary evaluation metric since it can be misleading (the "Accuracy Mirage") — Macro F1 Score was used instead, treating all three classes as equally important.


## 📈 Visualizations

The visuals/ folder contains all generated plots:


Pairplot & Correlation Heatmap
Elbow Curve (optimal K selection)
Algorithm Comparison Chart
Decision Boundary
Learning Curve
ROC Curves
PCA Projection
Confusion Matrices for all 5 models



## 🌐 Live Web Application

A fully interactive Streamlit app (app/app.py) with three tabs:


Live Prediction — Adjust feature values using sliders and get real-time species predictions with a confidence bar chart
Model Insights — Explore all training visualizations (pairplots, heatmaps, ROC curves, decision boundaries, etc.) generated from actual model output
Batch Classification — Upload a CSV of multiple flower measurements and download bulk predictions



## 📁 Project Structure

iris_project/
├── app/
│   └── app.py                  # Streamlit web application
├── data/
│   ├── iris_raw.csv            # Raw dataset
│   ├── model_comparison.csv    # Metrics for all 5 models
│   └── full_report.json        # Detailed classification reports
├── models/
│   ├── best_model.joblib       # Trained KNN model
│   └── scaler.joblib           # Fitted StandardScaler
├── visuals/                    # All generated plots (PNG)
├── train_pipeline.py           # Full training pipeline
├── predict_cli.py              # Command-line predictor
├── requirements.txt
└── README.md


## ⚙️ Installation & Usage

## 1. Clone the repository

bashgit clone https://github.com/Soni875612/<repo-name>.git
cd iris_project

## 2. Install dependencies

bashpip install -r requirements.txt

## 3. Run the training pipeline

bashpython3 train_pipeline.py

## 4. Run a quick CLI prediction

bashpython3 predict_cli.py 5.1 3.5 1.4 0.2

## 5. Launch the web app

bashstreamlit run app/app.py


## 🛠️ Tech Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · Seaborn · Streamlit · joblib


## 🎯 Key Learnings


Importance of feature scaling for distance-based algorithms
Using the Elbow Method and GridSearchCV for principled hyperparameter selection
Why Macro F1 is a more reliable metric than raw accuracy for multi-class problems
Deploying a trained ML model behind an interactive, real-time web interface



## 👩‍💻 Author

Soni 

## Project Images
<img width="1866" height="857" alt="image" src="https://github.com/user-attachments/assets/1cc8c9c8-2178-400f-bf7a-c1d4087cc50c" />

<img width="1857" height="876" alt="image" src="https://github.com/user-attachments/assets/01e87470-1c6b-40d1-bf82-1fde9a81d361" />

<img width="1918" height="915" alt="image" src="https://github.com/user-attachments/assets/5794da95-b13f-4bc2-9a94-1069eddf1f67" />

<img width="1835" height="707" alt="image" src="https://github.com/user-attachments/assets/4671d8f4-8db7-4d80-8467-eceb3486863c" />

<img width="1851" height="803" alt="image" src="https://github.com/user-attachments/assets/969e13fa-2911-4fa1-9ed0-1e6fdab27578" />

<img width="1823" height="807" alt="image" src="https://github.com/user-attachments/assets/7bfa80ee-386b-4309-a9ec-dd0de92e34ef" />

<img width="1871" height="567" alt="image" src="https://github.com/user-attachments/assets/71173773-7404-4e25-a5f2-1c8625ac72e6" />

<img width="1906" height="912" alt="image" src="https://github.com/user-attachments/assets/cec3e4e7-dbd2-40f9-bac2-c88674b97447" />

<img width="1908" height="816" alt="image" src="https://github.com/user-attachments/assets/763049b0-1227-446d-b40a-f6cec33b3759" />

## 🔗 LinkedIn: linkedin.com/in/soni-devi-131a9938b | 
## 💻 GitHub: github.com/Soni875612 | 
## 🧩 LeetCode: leetcode.com/u/soni_2007



## 📄 License

This project was developed as part of the DecodeLabs Industrial Training Kit. Free to use for learning and reference purposes.
