# ai-ml-project-about-enengy-efficiency
# Building Energy Efficiency Prediction

This is my individual project for the **Winter Series 2026 - ACE - AI & ML** workshop. I chose **Problem Statement #8: Building Energy Efficiency Prediction**.

The goal of this project is pretty practical: given basic architectural design details of a building (like its height, roof area, surface area, and window glazing), can we predict how much **Heating Load** and **Cooling Load** it will need? Being able to estimate this early in the design stage helps architects plan more energy-efficient buildings.

## About the Dataset
- **Name:** UCI Energy Efficiency Dataset (ID: 242)
- **Link:** https://archive.ics.uci.edu/dataset/242/energy+efficiency
- **Details:** 768 simulated building configurations with 8 numerical input features (`X1`–`X8`) and 2 continuous target variables (`Y1`: Heating Load, `Y2`: Cooling Load).
- I loaded the dataset directly into Python using the `ucimlrepo` library.

## How I Approached the Project
1. **Data Checking & Cleaning:** After loading the data into Pandas, I renamed the columns to readable names so my graphs and outputs were easier to follow. I checked for missing values and duplicate rows—luckily, this dataset is very clean with 0 missing values and 0 duplicates.
2. **Exploratory Data Analysis (EDA):** I checked summary statistics and plotted a correlation heatmap (`correlation_heatmap.png`). Right away, I noticed that **Overall Height**, **Roof Area**, and **Surface Area** had the strongest relationships with both heating and cooling loads, while **Orientation** barely seemed to matter.
3. **Train-Test Split & Scaling:** I split the data into 80% training and 20% testing (`random_state=42`). I used `StandardScaler` for Linear Regression (fitting it only on the training data to prevent data leakage), while keeping the raw values for Random Forest since tree-based models don't require feature scaling.
4. **Model Training:** I trained and compared two regression models separately for Heating Load and Cooling Load:
   - **Linear Regression** (as a simple baseline)
   - **Random Forest Regressor** (to capture non-linear patterns in the building geometry)
5. **Saving the Models:** I saved the better-performing Random Forest models using `joblib` (`rf_model_Heating_Load.pkl` and `rf_model_Cooling_Load.pkl`) so they can be reused later without retraining.

## Results
Here is how both models performed on the unseen test data:

| Target | Model | MAE | RMSE | R² Score |
| :--- | :--- | :---: | :---: | :---: |
| **Heating Load (Y1)** | Linear Regression | 2.182 | 3.025 | 0.9122 |
| **Heating Load (Y1)** | **Random Forest** | **0.352** | **0.488** | **0.9977** |
| **Cooling Load (Y2)** | Linear Regression | 2.195 | 3.145 | 0.8932 |
| **Cooling Load (Y2)** | **Random Forest** | **1.064** | **1.711** | **0.9684** |

## What I Learned / Key Takeaways
- **Random Forest worked much better** than Linear Regression for both targets. It dropped the error significantly and explained **99.77%** of the variance for Heating Load and **96.84%** for Cooling Load.
- Looking at the feature importance plots, **Relative Compactness**, **Surface Area**, **Overall Height**, and **Roof Area** were the biggest drivers of energy efficiency. **Orientation** had almost zero impact on the predictions.
- Overall, doing this end-to-end helped me understand how EDA, proper train-test splitting, scaling, and choosing the right evaluation metrics (MAE, RMSE, R²) fit together in a real ML workflow.

## Files in This Repository
- `project12.py` — Main Python script covering data loading, EDA, preprocessing, model training, evaluation, and saving the models.
- `correlation_heatmap.png` — Correlation between building features and energy loads.
- `actual_vs_pred_Heating_Load.png` & `actual_vs_pred_Cooling_Load.png` — Actual vs. predicted plots for Random Forest.
- `feature_importance_Heating_Load.png` & `feature_importance_Cooling_Load.png` — Most influential design features.
- `rf_model_Heating_Load.pkl` & `rf_model_Cooling_Load.pkl` — Saved trained models.

## How to Run the Code
If you want to run this on your own machine:
```bash
pip install ucimlrepo pandas numpy matplotlib seaborn scikit-learn joblib
python project12.py
