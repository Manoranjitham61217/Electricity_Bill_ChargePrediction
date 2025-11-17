import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Electricity Bill Prediction", layout="wide")

st.title("⚡ Electricity Bill Prediction App (Random Forest Regressor)")
df = pd.read_csv("electricity_bill.csv")
df["Charge"] = df["Charge"].replace('[\$,]', '', regex=True).astype(float)
df["Read Date"] = pd.to_datetime(df["Read Date"], dayfirst=True)
df["Day"] = df["Read Date"].dt.day
df["Year"] = df["Read Date"].dt.year

X = df[["Usage", "Usage per day", "Average Temperature", "Day", "Year"]]
y = df["Charge"]
model = joblib.load("electricity_model.pkl")
st.sidebar.header("Enter Electricity Usage Details")

usage = st.sidebar.number_input("Usage (kWh)", min_value=0, value=500)
usage_per_day = st.sidebar.number_input("Usage Per Day", min_value=0.0, value=25.0)
avg_temp = st.sidebar.number_input("Average Temperature (°F)", min_value=0.0, value=40.0)
read_date = st.sidebar.date_input("Read Date")
input_df = pd.DataFrame({
    "Usage": [usage],
    "Usage per day": [usage_per_day],
    "Average Temperature": [avg_temp],
    "Day": [read_date.day],
    "Year": [read_date.year]
})
st.subheader("🔮 Predicted Electricity Bill")

if st.button("Predict Bill"):
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Predicted Charge: **${prediction:.2f}**")

