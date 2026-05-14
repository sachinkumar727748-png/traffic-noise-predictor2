import streamlit as st
import numpy as np
import pandas as pd
import joblib
import sklearn
import os
import base64

# Set page config
st.set_page_config(page_title="Traffic Noise Prediction System", page_icon="🚦", layout="centered")

# Helper function to load image and convert to base64
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

logo_base64 = get_base64_image("static/logo.png")

# Custom CSS to match index.html
st.markdown(f"""
    <style>
    /* Background Gradient */
    .stApp {{
        background: linear-gradient(to right, #134e4a, #86efac);
    }}
    
    /* Main Container Styling */
    # .main-container {{
    #     background-color: white;
    #     padding: 30px;
    #     border-radius: 15px;
    #     box-shadow: 0 10px 25px rgba(0,0,0,0.2);
    #     margin-bottom: 30px;
    # }}
    
    /* Header Styling */
    .custom-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 15px 40px;
        background: white;
        margin: 0;
        border-bottom: 2px solid #14532d;
    }}
    
    .header-text {{
        font-size: 20px;
        font-weight: bold;
        color: #14532d;
        text-align: right;
    }}
    
    /* Footer Styling */
    .footer {{
        text-align: center;
        padding: 20px;
        background: white;
        margin-top: 40px;
        border-radius: 15px;
        font-size: 14px;
        color: #333;
        box-shadow: 0 -5px 15px rgba(0,0,0,0.1);
    }}
    
    h1 {{
        color: #166534;
        text-align: center;
    }}
    
    .stButton>button {{
        background-color: #14532d !important;
        color: white !important;
        border-radius: 25px !important;
        padding: 10px 30px !important;
        display: block;
        margin: 0 auto;
    }}
    
    .results-box {{
        background-color: #f1f5f9;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #14532d;
        color: #000000;
    }}
    </style>
    
    <div class="custom-header">
        <img src="data:image/png;base64,{logo_base64}" height="80">
        <div class="header-text">
            Motilal Nehru National Institute of Technology, Allahabad
        </div>
    </div>
    """, unsafe_allow_html=True)

# Cache models and scalers
@st.cache_resource
def load_assets():
    try:
        model_A = joblib.load("model_A.pkl")
        model_C = joblib.load("model_C.pkl")
        scaler_A = joblib.load("scaler_A.pkl")
        scaler_C = joblib.load("scaler_C.pkl")
        return model_A, model_C, scaler_A, scaler_C
    except:
        return None, None, None, None

model_A, model_C, scaler_A, scaler_C = load_assets()

# Main UI
with st.container():
    # st.markdown('<div class="main-container">', unsafe_allow_html=True)
    st.markdown("<h1>Traffic Noise Prediction System</h1>", unsafe_allow_html=True)
    
    # Inputs
    col1, col2 = st.columns(2)
    with col1:
        two_w = st.number_input("2W", value=None, min_value=0)
        three_w = st.number_input("3W", value=None, min_value=0)
        car = st.number_input("Car / LMV", value=None, min_value=0)
    with col2:
        bus = st.number_input("Bus / Truck", value=None, min_value=0)
        tractor = st.number_input("Tractor", value=None, min_value=0)

    # Prediction
    if st.button("🔍 Calculate"):
        if model_A and scaler_A:
            features = ["2W", "3W", "Car/LMV", "Bus/Truck", "Tractor"]
            input_df = pd.DataFrame([[two_w, three_w, car, bus, tractor]], columns=features)
            
            scaled_A = scaler_A.transform(input_df)
            scaled_C = scaler_C.transform(input_df)
            
            leq_A = model_A.predict(scaled_A)[0]
            leq_C = model_C.predict(scaled_C)[0]
            
            pcu = (0.75 * two_w) + (1.2 * three_w) + car + (2.5 * bus) + (3 * tractor)
            pcnu_A = pcu * (10 ** ((leq_A - 72) / 10))
            pcnu_C = pcu * (10 ** ((leq_C - 77) / 10))

            st.markdown(f"""
                <div class="results-box">
                    <h3>Prediction Results</h3>
                    <p><b>Leq(A):</b> {leq_A:.2f} dB</p>
                    <p><b>Leq(C):</b> {leq_C:.2f} dB</p>
                    <p><b>PCU:</b> {pcu:.2f}</p>
                    <p><b>PCNU (A × PCU):</b> {pcnu_A:.2f}</p>
                    <p><b>PCNU (C × PCU):</b> {pcnu_C:.2f}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.error("Assets could not be loaded. Please check model files.")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer">
        <h3>Traﬃc Noise Assessment, Modelling and Its Impact on Human Health: A Case Study of Prayagraj</h3>
        <p><b>BY:- Sachin Kumar (2024EN14)</b></p>
        <p>Environmental Engineering | Civil Engineering Department</p>
        <p>Contact: Sachinkumar727748@gmail.com</p>
        <p><b>Under Guidance of :- Prof. R C Vaishya</b></p>
        <p>MNNIT Allahabad</p>
    </div>
    """, unsafe_allow_html=True)

