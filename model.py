
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)

# Load and clean dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df.dropna(subset=["TotalCharges"], inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["customerID"], inplace=True)

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# Identify column types
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
}

results = {}
best_model = None
best_score = 0
best_name = ""

# Train and evaluate models
for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    results[name] = auc

    print("\n================================")
    print(name)
    print("================================")
    print("Accuracy:", round(accuracy, 4))
    print("ROC-AUC:", round(auc, 4))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    if auc > best_score:
        best_score = auc
        best_model = pipeline
        best_name = name

# Create output folder
os.makedirs("visualizations", exist_ok=True)

# Confusion matrix for best model
best_predictions = best_model.predict(X_test)

plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, best_predictions),
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("visualizations/confusion_matrix.png", dpi=300)
plt.show()

# ROC curve
plt.figure(figsize=(7, 5))
RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.title(f"ROC Curve - {best_name}")
plt.tight_layout()
plt.savefig("visualizations/roc_curve.png", dpi=300)
plt.show()

# Save best model
joblib.dump(best_model, "churn_model.pkl")

print("\n================================")
print("MODEL TRAINING COMPLETED")
print("Best Model:", best_name)
print("Best ROC-AUC:", round(best_score, 4))
print("Saved model as churn_model.pkl")
