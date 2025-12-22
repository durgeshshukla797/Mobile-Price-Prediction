import streamlit as st
import numpy as np
import pickle
import pandas as pd

# -----------------------------
# Load the model, scaler, and power transformer
# -----------------------------
with open("mobile_price_predict.sav", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("power_transformer.pkl", "rb") as f:
    power_transformer = pickle.load(f)

# -----------------------------
# App Setup
# -----------------------------
st.set_page_config(page_title="📱 Mobile Price Range Prediction", layout="centered")
st.title("📱 Mobile Price Range Prediction App")

st.markdown("""
This app predicts the **Price Range** of a mobile phone based on its specifications.  
Enter real-world values below and click **Predict**.
""")

# -----------------------------
# User Inputs
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    battery_power = st.number_input("🔋 Battery Power (mAh)", min_value=500, max_value=2500, value=1200)
    ram = st.number_input("💾 RAM (MB)", min_value=256, max_value=4000, value=2000)
    int_memory = st.number_input("💽 Internal Memory (GB)", min_value=2, max_value=128, value=32)
    n_cores = st.slider("🧠 Number of Cores", 1, 8, 4)

with col2:
    px_height = st.number_input("🔳 Pixel Height", min_value=0, max_value=2000, value=800)
    px_width = st.number_input("🔲 Pixel Width", min_value=0, max_value=2000, value=1000)
    mobile_wt = st.number_input("⚖️ Mobile Weight (g)", min_value=80, max_value=250, value=150)
    sc_h = st.number_input("📏 Screen Height (cm)", min_value=5, max_value=20, value=10)
    sc_w = st.number_input("📐 Screen Width (cm)", min_value=3, max_value=10, value=5)

# Derived features
px_area = px_height * px_width
screen_area = sc_h * sc_w

# -----------------------------
# Predict Button
# -----------------------------
if st.button("🔮 Predict Price Range"):
    # Real-world input - IMPORTANT: Order must match training features
    feature_names = ['screen_area', 'n_cores', 'int_memory', 'mobile_wt', 'px_area', 'battery_power', 'ram']
    input_data = np.array([[screen_area, n_cores, int_memory, mobile_wt, px_area, battery_power, ram]])
    
    # Convert to DataFrame for transformations
    input_df = pd.DataFrame(input_data, columns=feature_names)

    # CRITICAL: Apply PowerTransformer to screen_area and px_area (same as training)
    # This transformation must happen BEFORE scaling
    input_df[['screen_area', 'px_area']] = power_transformer.transform(input_df[['screen_area', 'px_area']])

    # Scale input using saved scaler (after PowerTransformer)
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Labels
    price_dict = {
        0: "💰 Low Cost",
        1: "💸 Medium Cost",
        2: "💎 High Cost",
        3: "🚀 Very High Cost"
    }

    st.success(f"### Prediction: {price_dict.get(prediction, 'Unknown')}")
    st.balloons()
