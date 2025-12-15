import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------
# Page configuration
# ---------------------------------------
st.set_page_config(
    page_title="Electricity Bill Prediction",
    layout="wide"
)

st.title("⚡ Electricity Bill Prediction – Model Comparison")
st.write("This app compares multiple regression models on electricity billing data.")

# ---------------------------------------
# Load data
# ---------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_electricity_data.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ---------------------------------------
# Drop columns
# ---------------------------------------
drop_cols = [
    'City_Chennai', 'City_Delhi', 'City_Mumbai',
    'Month_Aug', 'Month_Dec', 'Month_Feb', 'Month_Jan',
    'Month_Jul', 'Month_Jun', 'Month_Mar', 'Month_May',
    'Month_Nov', 'Month_Oct', 'Month_Sep',
    'Payment_Mode_Cash', 'Payment_Mode_Online',
    'Tariff_Plan_Domestic', 'Tariff_Plan_Industrial'
]

df.drop(columns=drop_cols, inplace=True)

st.subheader("Remaining Columns")
st.write(df.columns.tolist())

# ---------------------------------------
# Feature selection
# ---------------------------------------
X = df[['Discount', 'Extra_Charges', 'Late_Payment_Flag', 'Unit_Cost', 'Units_Consumed']]
y = df['Bill_Amount']

# ---------------------------------------
# Train-test split
# ---------------------------------------
test_size = st.slider("Test size (%)", 10, 40, 20) / 100

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# ---------------------------------------
# Train models
# ---------------------------------------
if st.button("🚀 Train Models"):

    results = []

    # ---------- Model 1: Linear Regression ----------
    m1 = LinearRegression()
    m1.fit(X_train, y_train)
    y_pred1 = m1.predict(X_test)

    results.append([
        "Linear Regression",
        mean_squared_error(y_test, y_pred1),
        mean_absolute_error(y_test, y_pred1),
        np.sqrt(mean_squared_error(y_test, y_pred1)),
        r2_score(y_test, y_pred1)
    ])

    # ---------- Model 2: Decision Tree ----------
    m2 = DecisionTreeRegressor(criterion="squared_error", max_depth=5)
    m2.fit(X_train, y_train)
    y_pred2 = m2.predict(X_test)

    results.append([
        "Decision Tree",
        mean_squared_error(y_test, y_pred2),
        mean_absolute_error(y_test, y_pred2),
        np.sqrt(mean_squared_error(y_test, y_pred2)),
        r2_score(y_test, y_pred2)
    ])

    # ---------- Model 3: Random Forest ----------
    m3 = RandomForestRegressor(n_estimators=100, random_state=42)
    m3.fit(X_train, y_train)
    y_pred3 = m3.predict(X_test)

    results.append([
        "Random Forest",
        mean_squared_error(y_test, y_pred3),
        mean_absolute_error(y_test, y_pred3),
        np.sqrt(mean_squared_error(y_test, y_pred3)),
        r2_score(y_test, y_pred3)
    ])

    # ---------- Model 4: XGBoost ----------
    m4 = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    m4.fit(X_train, y_train)
    y_pred4 = m4.predict(X_test)

    results.append([
        "XGBoost",
        mean_squared_error(y_test, y_pred4),
        mean_absolute_error(y_test, y_pred4),
        np.sqrt(mean_squared_error(y_test, y_pred4)),
        r2_score(y_test, y_pred4)
    ])

    # ---------------------------------------
    # Results table
    # ---------------------------------------
    results_df = pd.DataFrame(
        results,
        columns=[
            "Model",
            "Mean Squared Error",
            "Mean Absolute Error",
            "Root Mean Squared Error",
            "R2 Score"
        ]
    )

    st.subheader("📊 Model Comparison")
    st.dataframe(results_df.style.format({
        "Mean Squared Error": "{:.3f}",
        "Mean Absolute Error": "{:.3f}",
        "Root Mean Squared Error": "{:.3f}",
        "R2 Score": "{:.3f}"
    }))

    # Highlight best model
    best_model = results_df.sort_values("R2 Score", ascending=False).iloc[0]
    st.success(f"🏆 Best Model: **{best_model['Model']}** (R² = {best_model['R2 Score']:.3f})")
