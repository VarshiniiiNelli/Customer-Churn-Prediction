
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df.dropna(subset=["TotalCharges"], inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["customerID"], inplace=True)

X = df.drop("Churn", axis=1)

# Load trained model
model = joblib.load("churn_model.pkl")

# Extract feature importance
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

if hasattr(classifier, "feature_importances_"):
    importance = classifier.feature_importances_

elif hasattr(classifier, "coef_"):
    importance = abs(classifier.coef_[0])

else:
    raise ValueError("Model does not support feature importance.")

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
top_features = importance_df.head(15)

print("\nTOP 15 FACTORS INFLUENCING CUSTOMER CHURN")
print(top_features.to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features Influencing Customer Churn")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance.png",
    dpi=300
)

plt.show()

# Save feature importance
importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature importance analysis completed!")
