from ucimlrepo import fetch_ucirepo 
energy_efficiency = fetch_ucirepo(id=242) 
  

X = energy_efficiency.data.features 
y = energy_efficiency.data.targets 
  
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Give columns readable names (optional, makes plots much clearer)
X = X.copy()
y = y.copy()
X.columns = [
    'Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area',
    'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Dist'
]
y.columns = ['Heating_Load', 'Cooling_Load']

# ---------------------------------------------------
# 1. DATA CLEANING & CHECKS (40% rubric)
# ---------------------------------------------------
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print("\nMissing values in X:\n", X.isnull().sum())
print("\nMissing values in y:\n", y.isnull().sum())
print("\nDuplicate rows in X:", X.duplicated().sum())

# ---------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------
full_df = pd.concat([X, y], axis=1)
print("\nSummary Statistics:\n", full_df.describe().round(2))

# Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(full_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap: Building Features vs Energy Loads")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# ---------------------------------------------------
# 3. TRAIN / TEST SPLIT & SCALING
# ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# 4. MODEL TRAINING & EVALUATION (30% rubric)
#    (Evaluated separately for Heating Load & Cooling Load)
# ---------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

for target_name in ['Heating_Load', 'Cooling_Load']:
    print(f"\n================ {target_name} ================")
    for model_name, model in models.items():
        # Use scaled data for Linear Regression, unscaled for Random Forest
        if model_name == "Linear Regression":
            model.fit(X_train_scaled, y_train[target_name])
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train[target_name])
            preds = model.predict(X_test)

        mae = mean_absolute_error(y_test[target_name], preds)
        rmse = np.sqrt(mean_squared_error(y_test[target_name], preds))
        r2 = r2_score(y_test[target_name], preds)

        print(f"{model_name} -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.4f}")

        # Save Actual vs Predicted plot for Random Forest
        if model_name == "Random Forest":
            plt.figure(figsize=(6, 5))
            plt.scatter(y_test[target_name], preds, alpha=0.7)
            plt.plot([y_test[target_name].min(), y_test[target_name].max()],
                     [y_test[target_name].min(), y_test[target_name].max()],
                     'r--', lw=2)
            plt.xlabel(f"Actual {target_name}")
            plt.ylabel(f"Predicted {target_name}")
            plt.title(f"Actual vs Predicted - {target_name} (Random Forest)")
            plt.tight_layout()
            plt.savefig(f"actual_vs_pred_{target_name}.png")
            plt.show()

            # Feature Importance
            importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
            plt.figure(figsize=(7, 4))
            importances.plot(kind='barh', color='teal')
            plt.title(f"Feature Importance - {target_name}")
            plt.tight_layout()
            plt.savefig(f"feature_importance_{target_name}.png")
            plt.show()

            # Save the trained model (Deployment deliverable)
            joblib.dump(model, f"rf_model_{target_name}.pkl")
