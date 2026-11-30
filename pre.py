
# ==========================================
# FLIGHT PRICE PREDICTION
# SUPERVISED MACHINE LEARNING
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("Clean_Dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())

# ==========================================
# 2. DATA CLEANING
# ==========================================

df.drop(columns=["Unnamed: 0", "flight"],
        inplace=True, errors="ignore")

df.drop_duplicates(inplace=True)

df["price"] = pd.to_numeric(
    df["price"], errors="coerce"
)

df.dropna(subset=["price"], inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:", df.shape)

# ==========================================
# 3. DEFINE FEATURES AND TARGET
# ==========================================

X = df.drop("price", axis=1)

y = df["price"]

print("\nInput Features:")
print(X.columns)

print("\nTarget Variable: price")

# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

categorical_features = X.select_dtypes(
    include=["object"]
).columns

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

# ==========================================
# 5. DATA PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# 7. MODEL TRAINING
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test, predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "R2 Percentage": r2 * 100
    })

    trained_models[name] = pipeline

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))
    print("R2 Percentage:", round(r2 * 100, 2), "%")

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE")
print(results_df)

# ==========================================
# 9. SELECT BEST MODEL
# ==========================================

best_model_name = results_df.loc[
    results_df["R2 Score"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    "flight_price_prediction_model.pkl"
)

print("\nModel Saved Successfully!")

# ==========================================
# 11. VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2 Percentage"
)

plt.title("Flight Price Prediction - Model Accuracy Comparison")
plt.ylabel("R2 Score (%)")
plt.xlabel("Machine Learning Models")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# ==========================================
# 12. ACTUAL VS PREDICTED
# ==========================================

predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.4
)

plt.xlabel("Actual Flight Price")
plt.ylabel("Predicted Flight Price")

plt.title("Actual vs Predicted Flight Prices")

plt.tight_layout()
plt.show()

# ==========================================
# 13. SAMPLE PREDICTION
# ==========================================

sample = X_test.iloc[[0]]

prediction = best_model.predict(sample)

print("\nSample Flight Details:")
print(sample)

print("\nPredicted Flight Price:",
      round(prediction[0], 2))

print("Actual Flight Price:",
      y_test.iloc[0])
