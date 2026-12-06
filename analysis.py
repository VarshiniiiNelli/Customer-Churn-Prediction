
# ==========================================
# CUSTOMER CHURN PREDICTION
# Complete Data Analysis
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create visualizations folder
os.makedirs("visualizations", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# ==========================================
# 1. DATASET OVERVIEW
# ==========================================

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# ==========================================
# 2. DATA QUALITY CHECK
# ==========================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

# ==========================================
# 3. DATA CLEANING
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df.dropna(subset=["TotalCharges"], inplace=True)
df.drop_duplicates(inplace=True)
df.drop(columns=["customerID"], inplace=True)

print("\n========== CLEANED DATASET ==========")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# ==========================================
# 4. EXPLORATORY DATA ANALYSIS
# ==========================================

sns.set_theme(style="whitegrid")

# Churn distribution
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("visualizations/churn_distribution.png", dpi=300)
plt.show()

# Churn by contract type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("visualizations/churn_by_contract.png", dpi=300)
plt.show()

# Monthly charges vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.savefig("visualizations/monthly_charges_vs_churn.png", dpi=300)
plt.show()

# Tenure vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.savefig("visualizations/tenure_vs_churn.png", dpi=300)
plt.show()

# Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png", dpi=300)
plt.show()

# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n========== ANALYSIS COMPLETED ==========")
print("Total customers:", len(df))
print("Churned customers:", (df["Churn"] == "Yes").sum())
print("Retained customers:", (df["Churn"] == "No").sum())
print("Churn rate:", round((df["Churn"] == "Yes").mean() * 100, 2), "%")

print("\nAll visualizations saved successfully!")
