import pandas as pd
import numpy as np

np.random.seed(42)

n_samples = 1000

# =========================
# NUMERIC FEATURES
# =========================
df = pd.DataFrame({
    "LotArea": np.random.randint(2000, 20000, n_samples),
    "YearBuilt": np.random.randint(1950, 2022, n_samples),
    "GrLivArea": np.random.randint(500, 4000, n_samples),
    "BedroomAbvGr": np.random.randint(1, 6, n_samples),
    "FullBath": np.random.randint(1, 4, n_samples),
    "GarageCars": np.random.randint(0, 4, n_samples),
    "Fireplaces": np.random.randint(0, 3, n_samples)
})

# =========================
# CATEGORICAL FEATURES
# =========================
df["Neighborhood"] = np.random.choice(
    ["Ames", "Brookside", "Crawford", "Edwards", "Gilbert"], n_samples
)

df["HouseStyle"] = np.random.choice(
    ["1Story", "2Story", "1.5Fin", "SLvl"], n_samples
)

df["KitchenQuality"] = np.random.choice(
    ["Fa", "TA", "Gd", "Ex"], n_samples
)

df["HeatingQC"] = np.random.choice(
    ["Fa", "TA", "Gd", "Ex"], n_samples
)

# =========================
# TARGET VARIABLE (SalePrice)
# =========================
df["SalePrice"] = (
    df["LotArea"] * 2.5 +
    df["GrLivArea"] * 80 +
    df["BedroomAbvGr"] * 5000 +
    df["FullBath"] * 7000 +
    df["GarageCars"] * 8000 +
    df["Fireplaces"] * 6000 +
    (df["YearBuilt"] - 1950) * 200
)

# Add noise
df["SalePrice"] += np.random.normal(0, 20000, n_samples)

# Ensure no negative prices
df["SalePrice"] = df["SalePrice"].clip(lower=50000)

# =========================
# SAVE CSV
# =========================
df.to_csv("house_data.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nSaved as house_data.csv")