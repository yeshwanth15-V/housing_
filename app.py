import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# -------------------------------
# Load Model & Scaler
# -------------------------------
model = pickle.load(open("model (1).pkl", "rb"))
scaler = pickle.load(open("scaler (1).pkl", "rb"))

# -------------------------------
# Title
# -------------------------------
st.title("🏠 California House Price Predictor")
st.write("Enter the house details below to estimate the house price.")

st.divider()

col1, col2 = st.columns(2)

with col1:

    longitude = st.number_input(
        "Longitude",
        value=-122.23,
        format="%.2f"
    )

    latitude = st.number_input(
        "Latitude",
        value=37.88,
        format="%.2f"
    )

    housing_median_age = st.number_input(
        "Housing Median Age",
        value=41
    )

    total_rooms = st.number_input(
        "Total Rooms",
        value=880
    )

    total_bedrooms = st.number_input(
        "Total Bedrooms",
        value=129
    )

with col2:

    population = st.number_input(
        "Population",
        value=322
    )

    households = st.number_input(
        "Households",
        value=126
    )

    median_income = st.number_input(
        "Median Income",
        value=8.3252,
        format="%.4f"
    )

    ocean = st.selectbox(
        "Ocean Proximity",
        [
            "<1H OCEAN",
            "INLAND",
            "ISLAND",
            "NEAR BAY",
            "NEAR OCEAN"
        ]
    )

st.divider()

if st.button("🏡 Predict House Price", use_container_width=True):

    input_data = pd.DataFrame({
        "longitude":[longitude],
        "latitude":[latitude],
        "housing_median_age":[housing_median_age],
        "total_rooms":[total_rooms],
        "total_bedrooms":[total_bedrooms],
        "population":[population],
        "households":[households],
        "median_income":[median_income],
        "ocean_proximity_INLAND":[0],
        "ocean_proximity_ISLAND":[0],
        "ocean_proximity_NEAR BAY":[0],
        "ocean_proximity_NEAR OCEAN":[0]
    })

    # One-Hot Encoding
    if ocean == "INLAND":
        input_data["ocean_proximity_INLAND"] = 1

    elif ocean == "ISLAND":
        input_data["ocean_proximity_ISLAND"] = 1

    elif ocean == "NEAR BAY":
        input_data["ocean_proximity_NEAR BAY"] = 1

    elif ocean == "NEAR OCEAN":
        input_data["ocean_proximity_NEAR OCEAN"] = 1

    # <1H OCEAN is the base category (all zeros)

    scaled = scaler.transform(input_data)

    prediction = model.predict(scaled)

    st.success(f"🏠 Estimated House Price")

    st.metric(
        label="Predicted Price",
        value=f"${prediction[0]:,.2f}"
    )
