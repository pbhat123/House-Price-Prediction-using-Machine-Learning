# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("house_data.csv")
print("Shape:", df.shape)

# =========================
# 3. BASIC INSPECTION
# =========================
print(df.head())
print(df.info())
print(df.describe())

# =========================
# 4. SPLIT FEATURES & TARGET
# =========================
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# Identify column types
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# =========================
# 5. PREPROCESSING PIPELINES
# =========================

# Numeric pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessors
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# =========================
# 6. MODEL
# =========================
model = RandomForestRegressor(random_state=42)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# =========================
# 7. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =========================
# 8. HYPERPARAMETER SEARCH (IMPROVED)
# =========================
param_distributions = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [None, 10, 20, 30, 50],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2", None],
    "model__bootstrap": [True, False]
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

print("\nBest Params:", search.best_params_)

# =========================
# 9. BEST MODEL
# =========================
best_model = search.best_estimator_

# =========================
# 10. CROSS-VALIDATION CHECK
# =========================
cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="r2")

print("\n===== CROSS VALIDATION =====")
print("CV R2 Mean:", cv_scores.mean())
print("CV R2 Std :", cv_scores.std())

# =========================
# 11. EVALUATION ON TEST SET
# =========================
y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== TEST PERFORMANCE =====")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.2f}")

# =========================
# 12. SAVE MODEL (PRODUCTION SAFE)
# =========================
model_package = {
    "model": best_model,
    "feature_columns": X.columns.tolist()
}

joblib.dump(model_package, "house_price_pipeline.pkl")
print("\nModel saved as house_price_pipeline.pkl")

# =========================
# 13. SAFE INFERENCE EXAMPLE
# =========================
sample = X_test.iloc[[0]]

# Check feature mismatch safety
missing_cols = set(X.columns) - set(sample.columns)
print("\nMissing columns in sample:", missing_cols)

prediction = best_model.predict(sample)

print("\nPredicted Price:", round(prediction[0], 2))