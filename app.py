
from flask import Flask, render_template, request
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "property_rental_price_500_samples (1).csv"

df = pd.read_csv(csv_path)

# Select features and target
X = df.drop(["Rent", "Property_ID"], axis=1)
y = df["Rent"]

# Identify categorical columns
categorical = X.select_dtypes(include=["object", "str"]).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ],
    remainder="passthrough"
)

# Create Machine Learning pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Train model
model.fit(X, y)

print("Machine Learning Model Trained Successfully!")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get user inputs
        input_data = pd.DataFrame([{
            "City": request.form["City"],
            "Locality": request.form["Locality"],
            "BHK": int(request.form["BHK"]),
            "Size_sqft": float(request.form["Size_sqft"]),
            "Bathrooms": int(request.form["Bathrooms"]),
            "Furnishing": request.form["Furnishing"],
            "Parking": request.form["Parking"],
            "Lift": request.form["Lift"],
            "Security": request.form["Security"],
            "Floor": int(request.form["Floor"]),
            "Property_Age_Years": int(request.form["Property_Age_Years"])
        }])

        # Predict monthly rent
        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction=f"{prediction:,.2f}"
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid property details."
        )


if __name__ == "__main__":
    app.run(debug=True)
