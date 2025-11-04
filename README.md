# Airbnb NYC Price Prediction

**Predicting listing price for Airbnb NYC (AB_NYC_2019)**  
This project performs exploratory data analysis, feature engineering, and regression modeling to predict Airbnb listing prices in New York City. Models were trained on a log-transformed price target and evaluated on the original price scale.

---

## Project overview
- **Dataset:** `AB_NYC_2019.csv` (used in notebook; shape printed in the notebook: **48,895 × 16**).  
- **Goal:** Predict listing price (USD). The notebook uses `log_price` for training and inverse-transforms model outputs for reporting RMSE / MAE on the original scale.
- **Key questions:** What factors drive price (neighbourhood, room type, availability, reviews)? How well can a tuned Random Forest predict price?

---

## What I built
- Data ingestion, cleaning, and exploratory data analysis (price distributions, correlations, maps).
- Feature engineering: one-hot encoding of categorical vars (neighbourhood_group, room_type), numeric features (availability_365, number_of_reviews, reviews_per_month, minimum_nights, distance to Central Park), and a log-transform of price.
- Modeling pipeline using `sklearn.pipeline.Pipeline` and `ColumnTransformer`.
- Models evaluated: median baseline, Linear Regression, Ridge, Random Forest. Hyperparameter tuning via `RandomizedSearchCV`.
- Model diagnostics: cross-validation, RMSE/MAE reported on original price scale, permutation importances and linear coefficients for interpretation.

---

## Key results
- **Baseline (median):** RMSE = 113.37, MAE = 70.14  
- **Linear Regression:** RMSE = 90.72, MAE = 50.01  
- **Random Forest (default CV):** RMSE = 85.39, MAE = 47.51  
- **Tuned Random Forest (RandomizedSearchCV):** **RMSE = 84.79, MAE = 46.35** (best reported)
- **Improvement:** ~**25.2%** RMSE reduction vs. baseline.

**Top predictors (per permutation importance & coefficients):**
- `neighbourhood_group` (Brooklyn and Bronx notable), `room_type` (Entire home/apt), `dist_centralpark`, `availability_365`, `minimum_nights`, `reviews_per_month`, `number_of_reviews`.

---

## Tech stack
- Python, Jupyter/Colab notebook  
- pandas, numpy, matplotlib, seaborn, plotly, folium (maps)  
- scikit-learn (Pipeline, ColumnTransformer, RandomForestRegressor, Ridge, RandomizedSearchCV, permutation_importance)  
- scipy, joblib

---

## How to run (quick)
1. Clone this repo.  
2. Ensure you have the dataset `AB_NYC_2019.csv` in the working directory (or update the notebook path).  
3. Install dependencies (example):
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate.bat       # Windows
pip install -r requirements.txt
