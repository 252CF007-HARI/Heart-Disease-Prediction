
# Heart Disease Prediction — Logistic Regression (Notebook script)
# This script performs data loading, EDA (histogram, boxplot, pie chart, scatter plot, pairplot via scatter_matrix),
# preprocessing, Logistic Regression training, evaluation (confusion matrix), and saves the model.
#
# To run: open in Jupyter Lab / Notebook, or run as a script with `python heart_disease_notebook.py`.
# The notebook expects 'heart_disease.csv' in the same folder.

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
import pickle

datafile = Path("heart_disease.csv")
if not datafile.exists():
    raise FileNotFoundError(f"{datafile} not found. Place your CSV in the same folder.")

df = pd.read_csv(datafile)
print("Data shape:", df.shape)
print(df.head())

# Basic target distribution pie chart
plt.figure(figsize=(5,5))
counts = df["target"].value_counts().sort_index()
plt.pie(counts, labels=["No Disease (0)","Disease (1)"], autopct="%1.1f%%")
plt.title("Target distribution (heart disease)")
plt.savefig("target_pie.png")
plt.close()

# Histograms for numeric features
numeric_cols = ["age","trestbps","chol","thalach","oldpeak"]
df[numeric_cols].hist(figsize=(10,8))
plt.tight_layout()
plt.savefig("histograms.png")
plt.close()

# Boxplot for numeric features
plt.figure(figsize=(8,6))
df[numeric_cols].boxplot()
plt.title("Boxplots of numeric features")
plt.savefig("boxplots.png")
plt.close()

# Scatter plot: cholesterol vs max heart rate, colored by target
plt.figure(figsize=(6,5))
target0 = df[df["target"]==0]
target1 = df[df["target"]==1]
plt.scatter(target0["chol"], target0["thalach"], label="No Disease (0)", alpha=0.6)
plt.scatter(target1["chol"], target1["thalach"], label="Disease (1)", alpha=0.6)
plt.xlabel("Cholesterol (mg/dl)")
plt.ylabel("Max Heart Rate Achieved")
plt.legend()
plt.title("Cholesterol vs Max Heart Rate (by target)")
plt.savefig("scatter_chol_thalach.png")
plt.close()

# Pairplot-like scatter matrix (uses pandas.plotting.scatter_matrix)
sm_cols = ["age","trestbps","chol","thalach","oldpeak"]
axes = scatter_matrix(df[sm_cols], figsize=(10,10), diagonal="hist")
plt.suptitle("Scatter matrix (pairplot-like)")
plt.savefig("scatter_matrix.png")
plt.close()

# Preprocessing and train/test split
X = df.drop(columns=["target"])
y = df["target"]
# Convert categorical-ish columns to dummy variables if needed (cp, thal, slope, ca are ordinal/categorical)
X = pd.get_dummies(X, columns=["cp","restecg","slope","thal"], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train logistic regression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_scaled, y_train)

# Predictions and evaluation
y_pred = clf.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\\n", cm)
print("\\nClassification report:\\n", classification_report(y_test, y_pred))

# Save confusion matrix figure
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0,1], ["No","Yes"])
plt.yticks([0,1], ["No","Yes"])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center", color="white")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

# ROC curve
y_score = clf.predict_proba(X_test_scaled)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1], linestyle="--")
plt.title(f"ROC curve (AUC = {roc_auc:.3f})")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.savefig("roc_curve.png")
plt.close()

# Feature importance (coefficients)
coef = pd.Series(clf.coef_[0], index=X.columns).sort_values(ascending=False)
coef.to_csv("feature_importance.csv")

# Save model, scaler, and metadata
with open("logistic_model.pkl","wb") as f:
    pickle.dump({"model": clf, "scaler": scaler, "columns": X.columns.tolist()}, f)

print("Saved model to logistic_model.pkl and feature importance to feature_importance.csv")
