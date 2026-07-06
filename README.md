# House Price Prediction using Machine Learning

A complete end-to-end machine learning project that generates a synthetic housing dataset, trains a house price prediction model, performs hyperparameter optimization, evaluates model performance, and saves the trained pipeline for future predictions.

## Features

* Generate a realistic synthetic housing dataset
* Data preprocessing using Scikit-learn Pipelines
* Automatic handling of numeric and categorical features
* Hyperparameter tuning with `RandomizedSearchCV`
* 5-fold cross-validation
* Model evaluation using:

  * MAE (Mean Absolute Error)
  * RMSE (Root Mean Squared Error)
  * R² Score
* Save the trained model with Joblib
* Safe inference example included

---

## Project Structure

```text
.
├── HouseDataCSVCreator.py      # Generates synthetic housing dataset
├── HousePricePredictor.py      # Trains and evaluates ML model
├── house_data.csv              # Generated dataset (after running)
├── house_price_pipeline.pkl    # Saved trained model
└── README.md
```

---

## Dataset

The dataset is synthetically generated and contains **1,000 housing records**.

### Numerical Features

* LotArea
* YearBuilt
* GrLivArea
* BedroomAbvGr
* FullBath
* GarageCars
* Fireplaces

### Categorical Features

* Neighborhood
* HouseStyle
* KitchenQuality
* HeatingQC

### Target

* SalePrice

The target price is generated from a weighted combination of housing features with additional random noise to simulate real-world data.

---

## Technologies Used

* Python 3
* Pandas
* NumPy
* Scikit-learn
* Joblib

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/house-price-prediction.git

cd house-price-prediction
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn joblib
```

---

## Usage

### Step 1: Generate the Dataset

```bash
python HouseDataCSVCreator.py
```

This creates:

```text
house_data.csv
```

---

### Step 2: Train the Model

```bash
python HousePricePredictor.py
```

The script will:

* Load the dataset
* Split training/testing data
* Preprocess features
* Perform hyperparameter optimization
* Evaluate model performance
* Save the trained pipeline

Output:

```text
house_price_pipeline.pkl
```

---

## Machine Learning Pipeline

The project uses a Scikit-learn Pipeline consisting of:

### Numerical Data

* Median imputation
* Standard scaling

### Categorical Data

* Most frequent imputation
* One-hot encoding

### Model

Random Forest Regressor

Hyperparameters are optimized using Randomized Search with 5-fold cross-validation.

---

## Model Evaluation

Performance metrics include:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score
* Cross-validation R² mean and standard deviation

---

## Saved Model

The trained model is saved as:

```text
house_price_pipeline.pkl
```

The saved package includes:

* Trained preprocessing pipeline
* Optimized Random Forest model
* Feature column names

---

## Future Improvements

* Train using a real housing dataset (such as the Ames Housing Dataset)
* Add feature importance visualization
* Build a Flask or FastAPI REST API
* Create a Streamlit web application
* Experiment with Gradient Boosting, XGBoost, or LightGBM
* Add model explainability using SHAP values

---

## License

This project is available under the MIT License.

---

## Author

Created as a machine learning project demonstrating data generation, preprocessing, model training, hyperparameter optimization, and deployment-ready model serialization using Scikit-learn.
