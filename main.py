# %%
import joblib
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
# %%
df=pd.read_csv("C:\\Users\\golla\\OneDrive\\Desktop\\PRO\\property_rental_price_500_samples (1).csv")
print(df)
# %% Data Exploration
print(df.info())
print(df.head())
print(df.tail())
print("/nColumns:")
print(df.columns)
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())
plt.figure(figsize=(8,5))

sns.histplot(df["Rent"], kde=True)

plt.title("Monthly House Rent Distribution")
plt.xlabel("Monthly Rent")
plt.ylabel("Number of Houses")

plt.show()

plt.figure(figsize=(12,6))

sns.barplot(
    data=df,
    x="Locality",
    y="Rent"
)

plt.xticks(rotation=90)
plt.title("Locality vs Monthly Rent")
plt.show()

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Size_sqft",
    y="Rent"
)

plt.title("House Size vs Monthly Rent")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15,5))

sns.boxplot(data=df, x="Parking", y="Rent", ax=axes[0])
sns.boxplot(data=df, x="Lift", y="Rent", ax=axes[1])
sns.boxplot(data=df, x="Security", y="Rent", ax=axes[2])

plt.tight_layout()
plt.show()

# %% Data Cleaning


print("Missing Values:")
print(df.isnull().sum())


print("\nDuplicate Records:")
print(df.duplicated().sum())


print("\nData Types:")
print(df.dtypes)


print("\nStatistical Summary:")
print(df.describe())

Q1 = df["Rent"].quantile(0.25)

Q3 = df["Rent"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR

upper = Q3 + 1.5 * IQR

outliers = df[
    (df["Rent"] < lower) |
    (df["Rent"] > upper)
]

print("Lower Limit:", lower)
print("Upper Limit:", upper)

print("Number of Outliers:", len(outliers))
# %% Inspect Outliers

print("Outlier House Details:")

print(outliers[[
    "City",
    "Locality",
    "Size_sqft",
    "BHK",
    "Furnishing",
    "Rent"
]].sort_values(by="Rent", ascending=False))



# %% Inspect Outliers

print("Outlier House Details:")

print(outliers[[
    "City",
    "Locality",
    "Size_sqft",
    "BHK",
    "Furnishing",
    "Rent"
]].sort_values(by="Rent", ascending=False))

# %% Feature Selection

X = df.drop(["Rent", "Property_ID"], axis=1)

y = df["Rent"]

print("Input Features (X):")
print(X.head())

print("\nTarget Variable (Y):")
print(y.head())

print("\nX Shape:", X.shape)
print("Y Shape:", y.shape)
# %%

# %% Identify Column Types

categorical = X.select_dtypes(
    include="object"
).columns.tolist()

numerical = X.select_dtypes(
    include="number"
).columns.tolist()

print("Categorical Columns:")
print(categorical)

print("\nNumerical Columns:")
print(numerical)
# %%
categorical = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical = X.select_dtypes(
    include="number"
).columns.tolist()

print("Categorical Columns:", categorical)
print("Numerical Columns:", numerical)
# %%
# %% Encoding

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical)
    ],
    remainder="passthrough"
)

print("Encoding setup completed!")
# %%
# %% Train Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)
# %%
# %% Linear Regression

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

model_lr = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
# %%
# Train model

model_lr.fit(X_train, y_train)

print("Linear Regression Model Trained Successfully!")

joblib.dump(model_lr, "rental_model.pkl")

print("Model saved successfully!")
# %%
# Prediction

y_pred_lr = model_lr.predict(X_test)

print("Actual Rent:")
print(y_test.head(10).values)

print("\nPredicted Rent:")
print(y_pred_lr[:10])
# %%
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(y_test, y_pred_lr)

rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))

r2 = r2_score(y_test, y_pred_lr)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
# %%
# %% Random Forest Regression

from sklearn.ensemble import RandomForestRegressor

model_rf = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])
# %%
model_rf.fit(X_train, y_train)

print("Random Forest Model Trained Successfully!")
# %%
y_pred_rf = model_rf.predict(X_test)

print("Actual Rent:")
print(y_test.head(10).values)

print("\nPredicted Rent:")
print(y_pred_rf[:10])
# %%
mae_rf = mean_absolute_error(y_test, y_pred_rf)

rmse_rf = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

r2_rf = r2_score(y_test, y_pred_rf)

print("Random Forest MAE:", mae_rf)
print("Random Forest RMSE:", rmse_rf)
print("Random Forest R2:", r2_rf)
# %%
# %% Final House Rent Prediction

new_house = pd.DataFrame([{
    "City": "Hyderabad",
    "Locality": "LB Nagar",
    "BHK": 2,
    "Size_sqft": 1100,
    "Bathrooms": 2,
    "Furnishing": "Semi-furnished",
    "Parking": "Yes",
    "Lift": "Yes",
    "Security": "Yes",
    "Floor": 3,
    "Property_Age_Years": 5
}])

predicted_rent = model_lr.predict(new_house)

print("Predicted Monthly House Rent: ₹",
      round(predicted_rent[0], 2))
# %%
# %% Actual vs Predicted Rent

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred_lr)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Rent")
plt.ylabel("Predicted Rent")
plt.title("Actual vs Predicted Rent")

plt.show()
# %%
