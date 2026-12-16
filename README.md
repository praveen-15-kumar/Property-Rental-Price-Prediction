# 🏠 Property Rental Price Prediction

## 📌 Project Overview

Property Rental Price Prediction is a Machine Learning project that predicts the monthly rental price of residential properties based on features such as location, property size, BHK, bathrooms, furnishing status, and parking availability.

The project uses Python and Machine Learning regression techniques to estimate rental prices. A Flask web application provides an interactive interface for users to enter property details and obtain rent predictions.

## 🎯 Problem Statement

Estimating the rental price of a property can be challenging due to variations in location, size, and available amenities.

The objective of this project is to build a Machine Learning model that predicts monthly house rent using historical property data.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Framework:** Flask
- **Frontend:** HTML, CSS
- **Development Environment:** VS Code
- **Version Control:** Git and GitHub

## 📂 Dataset Description

- Dataset: `property_rental_price_500_samples (1).csv`
- Number of samples: 500
- Type: Residential rental property data
- Target variable: Monthly Rent

### Important Features

- Location
- BHK
- Property Size
- Bathrooms
- Furnishing Status
- Parking Availability
- Monthly Rent

## 🔍 Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Missing Value Treatment
5. Outlier Detection and Treatment
6. Feature Selection
7. Categorical Data Encoding
8. Train-Test Split
9. Machine Learning Model Training
10. Model Evaluation
11. Flask Application Development
12. Rent Prediction

## 📊 Exploratory Data Analysis

EDA was performed to understand the dataset and identify patterns.

- Checked missing values and duplicate records.
- Analyzed numerical and categorical features.
- Studied the distribution of rental prices.
- Detected outliers using the IQR method.
- Visualized relationships between property features and rent.

## 🤖 Machine Learning Model

**Algorithm:** Linear Regression

The model learns the relationship between property characteristics and monthly rental prices.

The dataset was divided into training and testing sets to evaluate model performance.

## 📈 Model Evaluation

The Linear Regression model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 2392.66 |
| Root Mean Squared Error (RMSE) | 3068.38 |
| R² Score | 0.8961 |

The model achieved an R² score of approximately 89.61% on the test dataset.

## 🌐 Flask Web Application

A Flask-based web application was developed to make the trained Machine Learning model accessible through a web interface.

### Application Features

- User-friendly property input form.
- Enter property details.
- Predict monthly rental prices.
- Display the predicted rent in Indian Rupees (₹).

### Run the Application

**Step 1: Clone the repository**

```bash
git clone https://github.com/praveen-15-kumar/Property-Rental-Price-Prediction.git
```

**Step 2: Open the project folder**

```bash
cd Property-Rental-Price-Prediction
```

**Step 3: Create a virtual environment**

```bash
python -m venv .venv
```

**Step 4: Activate the environment (Windows)**

```bash
.venv\Scripts\activate
```

**Step 5: Install required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn flask
```

**Step 6: Run the Flask application**

```bash
python app.py
```

**Step 7: Open in your browser**

```text
http://127.0.0.1:5000/
```

## 📁 Project Structure

```text
Property-Rental-Price-Prediction/
│
├── main.py
├── app.py
├── rental_model.pkl
├── property_rental_price_500_samples (1).csv
│
├── templates/
│   └── index.html
│
├── README.md
└── .gitignore
```

## 🔮 Future Enhancements

- Add more property rental datasets.
- Improve model performance.
- Integrate additional Machine Learning algorithms.
- Improve the web application interface.
- Deploy the application online.
- Provide location-based rental price insights.

## 👨‍💻 Author

**Praveen Kumar**


GitHub: https://github.com/praveen-15-kumar

---

⭐ If you find this project useful, feel free to explore the repository!
