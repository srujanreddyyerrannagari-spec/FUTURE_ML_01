"""
Sales Forecasting System
=========================
Predicts future sales using historical business data (Sample - Superstore.csv)

Covers:
  1. Data cleaning & missing value handling
  2. Time-based feature engineering (date, month, seasonality)
  3. Forecasting using regression (Random Forest)
  4. Model evaluation & error analysis
  5. Business-friendly forecast visualizations
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# -------------------------------------------------------------------
# 1. LOAD & CLEAN DATA
# -------------------------------------------------------------------
df = pd.read_csv("Sample - Superstore.csv", encoding="latin1")

print("Initial shape:", df.shape)
print(df.isnull().sum())

# Remove duplicates and rows missing key fields
df.drop_duplicates(inplace=True)
df = df.dropna(subset=["Sales", "Quantity", "Discount", "Order Date"])

# -------------------------------------------------------------------
# 2. TIME-BASED FEATURE ENGINEERING
# -------------------------------------------------------------------
df["Order Date"] = pd.to_datetime(df["Order Date"])

df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month
df["Day"] = df["Order Date"].dt.day
df["Weekday"] = df["Order Date"].dt.dayofweek     # 0=Mon ... 6=Sun
df["Quarter"] = df["Order Date"].dt.quarter
df["IsWeekend"] = df["Weekday"].isin([5, 6]).astype(int)

# One-hot encode categorical columns
df = pd.get_dummies(df, columns=["Category", "Sub-Category"])

# -------------------------------------------------------------------
# 3. SEASONALITY ANALYSIS (business-friendly, explains trends)
# -------------------------------------------------------------------
monthly_avg = df.groupby("Month")["Sales"].mean()
weekday_avg = df.groupby("Weekday")["Sales"].mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
monthly_avg.plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Average Sales by Month")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Avg Sales ($)")

weekday_avg.plot(kind="bar", ax=axes[1], color="darkorange")
axes[1].set_title("Average Sales by Weekday")
axes[1].set_xlabel("Weekday (0=Mon, 6=Sun)")
axes[1].set_ylabel("Avg Sales ($)")
plt.tight_layout()
plt.savefig("seasonality_analysis.png", dpi=150)
plt.show()

# -------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# -------------------------------------------------------------------
feature_cols = ["Year", "Month", "Day", "Weekday", "Quarter", "IsWeekend",
                 "Quantity", "Discount"] + \
               [c for c in df.columns if c.startswith("Category_") or c.startswith("Sub-Category_")]

X = df[feature_cols]
Y = df["Sales"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# -------------------------------------------------------------------
# 5. TRAIN MODEL
# -------------------------------------------------------------------
model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, Y_train)

predictions = model.predict(X_test)

# -------------------------------------------------------------------
# 6. MODEL EVALUATION & ERROR ANALYSIS
# -------------------------------------------------------------------
mae = mean_absolute_error(Y_test, predictions)
rmse = np.sqrt(mean_squared_error(Y_test, predictions))
r2 = r2_score(Y_test, predictions)
mae_pct = (mae / Y_test.mean()) * 100

print("\n--- Model Evaluation ---")
print(f"Mean Absolute Error (MAE):  {mae:.2f}")
print(f"Root Mean Squared Error:    {rmse:.2f}")
print(f"R² Score:                   {r2:.3f}")
print(f"Average Actual Sales:       {Y_test.mean():.2f}")
print(f"MAE as % of Average Sales:  {mae_pct:.1f}%")

# Feature importance -> explains WHAT drives sales (business insight)
importances = pd.Series(model.feature_importances_, index=feature_cols)
importances = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="seagreen")
plt.gca().invert_yaxis()
plt.title("Top 10 Factors Driving Sales Predictions")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()

# -------------------------------------------------------------------
# 7. BUSINESS-FRIENDLY VISUALIZATION: Actual vs Predicted over time
# -------------------------------------------------------------------
# Attach dates back to test predictions for a real timeline (not order index)
results = pd.DataFrame({
    "Order Date": df.loc[Y_test.index, "Order Date"].values,
    "Actual": Y_test.values,
    "Predicted": predictions
}).sort_values("Order Date")

# Aggregate to monthly totals so stakeholders see a clean trend line
monthly_results = results.set_index("Order Date").resample("M")[["Actual", "Predicted"]].sum()

plt.figure(figsize=(12, 5))
plt.plot(monthly_results.index, monthly_results["Actual"], label="Actual Sales", marker="o")
plt.plot(monthly_results.index, monthly_results["Predicted"], label="Predicted Sales", marker="o")
plt.xlabel("Month")
plt.ylabel("Total Sales ($)")
plt.title("Monthly Sales Forecast: Actual vs Predicted")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("monthly_forecast.png", dpi=150)
plt.show()

# Optional: raw order-level comparison (first 100 test rows), kept for detail view
plt.figure(figsize=(10, 5))
plt.plot(Y_test.values[:100], label="Actual Sales")
plt.plot(predictions[:100], label="Predicted Sales")
plt.xlabel("Order Index")
plt.ylabel("Sales")
plt.title("Sales Forecasting (Order-Level Detail)")
plt.legend()
plt.tight_layout()
plt.savefig("order_level_forecast.png", dpi=150)
plt.show()

print("\nSaved charts: seasonality_analysis.png, feature_importance.png, "
      "monthly_forecast.png, order_level_forecast.png")