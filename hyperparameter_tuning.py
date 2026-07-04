import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Bengaluru_House_Data.csv")

# -----------------------------
# Data Preprocessing
# -----------------------------
df["size"] = df["size"].str.extract(r'(\d+)').astype(float)
df["total_sqft"] = pd.to_numeric(df["total_sqft"], errors="coerce")

df["bath"] = df["bath"].fillna(df["bath"].median())
df["balcony"] = df["balcony"].fillna(df["balcony"].median())
df["society"] = df["society"].fillna("Unknown")

df.dropna(inplace=True)

encoder = LabelEncoder()

for col in ["area_type", "availability", "location", "society"]:
    df[col] = encoder.fit_transform(df[col])

# -----------------------------
# Features & Target
# -----------------------------
X = df.drop("price", axis=1)
y = df["price"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Baseline Model
# -----------------------------
baseline = RandomForestRegressor(random_state=42)
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_r2 = r2_score(y_test, baseline_pred)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print("\nBaseline Performance")
print("----------------------------")
print("R2 Score :", round(baseline_r2,4))
print("RMSE     :", round(baseline_rmse,4))
print("MAE      :", round(baseline_mae,4))

# -----------------------------
# Grid Search
# -----------------------------
param_grid = {
    "n_estimators":[50,100,150],
    "max_depth":[10,20,None],
    "min_samples_split":[2,5],
    "min_samples_leaf":[1,2]
}

grid = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train,y_train)

print("\nBest Parameters")
print("----------------------------")
print(grid.best_params_)

best_model = grid.best_estimator_

pred = best_model.predict(X_test)

r2 = r2_score(y_test,pred)
rmse = np.sqrt(mean_squared_error(y_test,pred))
mae = mean_absolute_error(y_test,pred)

print("\nTuned Performance")
print("----------------------------")
print("R2 Score :", round(r2,4))
print("RMSE     :", round(rmse,4))
print("MAE      :", round(mae,4))

results = pd.DataFrame({
    "Model":["Baseline Random Forest","Tuned Random Forest"],
    "R2 Score":[baseline_r2,r2],
    "RMSE":[baseline_rmse,rmse],
    "MAE":[baseline_mae,mae]
})

results.to_csv("tuning_results.csv",index=False)

print("\nResults saved to tuning_results.csv")