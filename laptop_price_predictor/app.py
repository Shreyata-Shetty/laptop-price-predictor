
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------
# Load trained model and dataset
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / 'pipe.pkl', 'rb') as file:
    pipe = pickle.load(file)

with open(BASE_DIR / 'df.pkl', 'rb') as file:
    df = pickle.load(file)


# --------------------------------
# Streamlit Application
# --------------------------------

st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="centered"
)

st.title("💻 Laptop Price Predictor")
st.write("Enter your laptop configuration to predict its price.")


# Brand
company = st.selectbox(
    'Brand',
    sorted(df['Company'].dropna().unique())
)

# Laptop type
type_name = st.selectbox(
    'Type',
    sorted(df['TypeName'].dropna().unique())
)

# RAM
ram = st.selectbox(
    'RAM (in GB)',
    [2, 4, 6, 8, 12, 16, 24, 32, 64]
)

# Weight
weight = st.number_input(
    'Weight of Laptop (kg)',
    min_value=0.1,
    max_value=10.0,
    value=1.5
)

# Touchscreen
touchscreen = st.selectbox(
    'Touchscreen',
    ['No', 'Yes']
)

# IPS
ips = st.selectbox(
    'IPS Display',
    ['No', 'Yes']
)

# Screen size
screen_size = st.slider(
    'Screen Size (inches)',
    10.0,
    18.0,
    13.0
)

# Resolution
resolution = st.selectbox(
    'Screen Resolution',
    [
        '1920x1080',
        '1366x768',
        '1600x900',
        '3840x2160',
        '3200x1800',
        '2880x1800',
        '2560x1600',
        '2560x1440',
        '2304x1440'
    ]
)

# CPU
cpu = st.selectbox(
    'CPU',
    sorted(df['Cpu brand'].dropna().unique())
)

# HDD
hdd = st.selectbox(
    'HDD (in GB)',
    [0, 128, 256, 512, 1024, 2048]
)

# SSD
ssd = st.selectbox(
    'SSD (in GB)',
    [0, 8, 128, 256, 512, 1024]
)

# GPU
gpu = st.selectbox(
    'GPU',
    sorted(df['Gpu brand'].dropna().unique())
)

# Operating System
os_name = st.selectbox(
    'Operating System',
    sorted(df['os'].dropna().unique())
)


# --------------------------------
# Predict Laptop Price
# --------------------------------

if st.button('Predict Price'):

    # Convert Yes/No into 1/0
    touchscreen_value = 1 if touchscreen == 'Yes' else 0
    ips_value = 1 if ips == 'Yes' else 0

    # Calculate PPI
    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])

    ppi = (
        (X_res ** 2 + Y_res ** 2) ** 0.5
    ) / screen_size

    # Create input DataFrame
    query = pd.DataFrame(
        [[
            company,
            type_name,
            ram,
            weight,
            touchscreen_value,
            ips_value,
            ppi,
            cpu,
            hdd,
            ssd,
            gpu,
            os_name
        ]],
        columns=[
            'Company',
            'TypeName',
            'Ram',
            'Weight',
            'Touchscreen',
            'Ips',
            'ppi',
            'Cpu brand',
            'HDD',
            'SSD',
            'Gpu brand',
            'os'
        ]
    )

    try:
        # Predict price
        prediction = pipe.predict(query)[0]

        # Convert log price back to original price
        predicted_price = np.exp(prediction)

        st.success(
            f"Predicted Laptop Price: ₹{predicted_price:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
