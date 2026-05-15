
# 1. Use necessary Libraries
import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib
import numpy as np

# 2. Download the model from the Model Hub
model_path = hf_hub_download(repo_id="svpuranik/predictive-maintenance-project-models-deployment",
                             filename="optimal_engine_predictive_maintenance_model_v1.joblib")

# 3. Load the model
engine_predictive_maintainer = joblib.load(model_path)

# 4. Download the dataset from Hugging Face hub
dataset_path = hf_hub_download(repo_id="svpuranik/predictive-maintenance-project-data-deployment",
                               filename="engine_data.csv",
                               repo_type="dataset")
# 5. Use the dataset for min-max value
df_app_data = pd.read_csv(dataset_path)
df_app_data.columns = df_app_data.columns.str.replace(' ', '_')

# 6. UI page layout creation
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# Streamlit UI for Engine failure prediction
st.title("⚙️ Engine Predictive Maintenance System ⚙️")

st.markdown("""
### Data driven Engine Health Monitoring Platform

Monitor engine performance using real-time sensor analytics and predictive maintenance capabilities of this application.

✅ Real-time engine condition monitoring
✅ Early failure risk detection
✅ Predictive maintenance recommendations
✅ Reduced downtime and operational costs
""")

st.divider()

# Feature Descriptions - Sensor data
feature_descriptions = {
    'Engine rpm': 'The number of revolutions per minute (RPM) of the engine, indicating engine speed. It is defined in Revolutions per Minute (RPM).',
    'Lub oil pressure': 'The pressure of the lubricating oil in the engine, essential for reducing friction and wear. It is defined in bar or kilopascals (kPa).',
    'Fuel pressure': 'The pressure at which fuel is supplied to the engine, critical for proper combustion. It is defined in bar or kilopascals (kPa).',
    'Coolant pressure': 'The pressure of the engine coolant, affecting engine temperature regulation. It is defined in bar or kilopascals (kPa).',
    'lub oil temp': 'The temperature of the lubricating oil, which impacts viscosity and engine performance. It is defined in degrees Celsius (°C).',
    'Coolant temp': 'The temperature of the engine coolant, crucial for preventing overheating. It is defined in degrees Celsius (°C).'
}

# Engineered Feature Descriptions
engineered_feature_descriptions = {
    'Fuel/Lub Oil Pressure Ratio': 'Indicates the relationship between fuel delivery pressure and lubrication system pressure.',
    'Fuel/Coolant Pressure Ratio': 'Represents the balance between coolant system pressure and fuel system pressure.',
    'Effective Cooling Temperature': 'Difference between coolant temperature and lubrication oil temperature in degrees Celsius (°C).',
}

# Display feature descriptions
st.sidebar.title("Feature Descriptions - Sensor data")

# Show description in sidebar page
for feature, description in feature_descriptions.items():
    st.sidebar.markdown(f"**{feature}:**")
    st.sidebar.info(description)

st.sidebar.title("Engineered Feature Descriptions")

for feature, description in engineered_feature_descriptions.items():
    st.sidebar.markdown(f"**{feature}:**")
    st.sidebar.info(description)

# 7. User input collection
st.subheader("📡 Engine key parameter selector 📡")

engine_rpm_min_value = 55
engine_rpm = st.slider(label="Engine RPM", min_value=(engine_rpm_min_value), max_value=(df_app_data["Engine_rpm"].max() + 11),
                       value=(engine_rpm_min_value), step=1, key="engine_rpm", help="Select current engine RPM")

lub_oil_pressure = st.slider(label="Lubrication Oil Pressure (kPa)", min_value=(df_app_data["Lub_oil_pressure"].min()),
                             max_value=(df_app_data["Lub_oil_pressure"].max()), value=(df_app_data["Lub_oil_pressure"].min()),
                             step=0.01, key="lub_oil_pressure", help="Select Lubrication system pressure")

fuel_pressure = st.slider(label="Fuel Pressure (kPa)", min_value=(df_app_data["Fuel_pressure"].min()),
                          max_value=(df_app_data["Fuel_pressure"].max()), value=(df_app_data["Fuel_pressure"].min()),
                          step=0.01, key="fuel_pressure", help="Select Fuel injection pressure")

coolant_pressure = st.slider(label="Coolant Pressure (kPa)", min_value=(df_app_data["Coolant_pressure"].min()),
                             max_value=(df_app_data["Coolant_pressure"].max()), value=(df_app_data["Coolant_pressure"].min()),
                             step=0.01, key="coolant_pressure", help="Select Pressure within engine cooling system")

lub_oil_temp_min_val = 65.0
lub_oil_temp = st.slider(label="Lubrication Oil Temperature (°C)", min_value=(lub_oil_temp_min_val), max_value=(df_app_data["lub_oil_temp"].max()),
                         value=(lub_oil_temp_min_val), step=0.01, key="lub_oil_temp", help="Select Temperature of engine lubrication oil")

coolant_temp_min_val = 55.0
coolant_temp = st.slider(label="Coolant Temperature (°C)", min_value=(coolant_temp_min_val), max_value=(df_app_data["Coolant_temp"].max() - 90.0),
                         value=(coolant_temp_min_val), step=0.01, key="coolant_temp", help="Select Temperature of engine coolant system")

# 8. Formulating engineered features
fuel_lub_oil_pressure_ratio = (np.round(fuel_pressure / lub_oil_pressure, 3) if lub_oil_pressure != 0 else 0.0)
fuel_coolant_pressure_ratio = (np.round(coolant_pressure / fuel_pressure, 3) if fuel_pressure != 0 else 0.0)
effective_cooling_temp = np.round(coolant_temp - lub_oil_temp, 3)

# Engine Rpm mode Categorisation
if engine_rpm <= 496:
    engine_mode = "Idle_mode"
elif engine_rpm <= 933:
    engine_mode = "Low_Speed_mode"
elif engine_rpm <= 1368:
    engine_mode = "Normal_mode"
elif engine_rpm <= 1804:
    engine_mode = "High_Load_mode"
else:
    engine_mode = "Critical_mode"

# Coolant temperature Categorisation
if coolant_temp < 80.00:
    coolant_temp_bin = "Low_coolant_temp"
elif coolant_temp <= 105.00:
    coolant_temp_bin = "Normal_coolant_temp"
else:
    coolant_temp_bin = "High_coolant_temp"

# Lubrication oil temperature Categorisation
if lub_oil_temp < 77.50:
    lub_oil_temp_bin = "Low_lub_oil_temp"
elif lub_oil_temp <= 83.50:
    lub_oil_temp_bin = "Normal_lub_oil_temp"
else:
    lub_oil_temp_bin = "High_lub_oil_temp"

st.divider()

# 9. UI functionality creation
if "show_preview" not in st.session_state:
    st.session_state.show_preview = False

st.subheader(" 🔍 Engine Parameters Overview 🔍 ")

# Preview selection button - for displaying selected parameters and engineered features
if st.button("Preview Selection"):
    st.session_state.show_preview = True

if st.session_state.show_preview:

    st.markdown(f"#### 📶 **Current Sensor Values**")

    col1, col2, col3 = st.columns(3)

    col1.metric("Engine RPM", engine_rpm)
    col2.metric("Lub Oil Pressure", f"{lub_oil_pressure} kPa")
    col3.metric("Fuel Pressure", f"{fuel_pressure} kPa")

    col1, col2, col3 = st.columns(3)

    col1.metric("Coolant Pressure", f"{coolant_pressure} kPa")
    col2.metric("Lub Oil Temp", f"{lub_oil_temp} °C")
    col3.metric("Coolant Temp", f"{coolant_temp} °C")

    st.markdown(f"#### ⚡ **Engineered Features**")

    col1, col2, col3 = st.columns(3)

    col1.metric("Fuel/Lub Pressure Ratio", fuel_lub_oil_pressure_ratio)
    col2.metric("Fuel/Coolant Pressure Ratio", fuel_coolant_pressure_ratio)
    col3.metric("Effective Cooling Temp", f"{effective_cooling_temp} °C" )

    col1, col2, col3 = st.columns(3)

    col1.metric("Engine Mode", engine_mode)
    col2.metric("Coolant Status", coolant_temp_bin)
    col3.metric("Lub Oil Status", lub_oil_temp_bin)

st.divider()

# 10. Dataframe formation for inferencing
input_data = pd.DataFrame({
    # Sensor data input
    "Engine_rpm": [engine_rpm],
    "Lub_oil_pressure": [lub_oil_pressure],
    "Fuel_pressure": [fuel_pressure],
    "Coolant_pressure": [coolant_pressure],
    "lub_oil_temp": [lub_oil_temp],
    "Coolant_temp": [coolant_temp],
    # Engineered features - Numerical
    "Fuel_Lub_oil_pressure_ratio": [fuel_lub_oil_pressure_ratio],
    "Fuel_Coolant_pressure_ratio": [fuel_coolant_pressure_ratio],
    "Effective_cooling_temperature": [effective_cooling_temp],
    # Engineered features - Categorical
    "Engine_Mode_RPM": [engine_mode],
    "Coolant_temp_bin": [coolant_temp_bin],
    "lub_oil_temp_bin": [lub_oil_temp_bin]

})

# 11. Inferencing

# Function to predict engine condition
def predict_engine_condition(input_data, classification_threshold=0.55):

    # Failure probability
    failure_probability = (engine_predictive_maintainer.predict_proba(input_data)[:, 1])[0]

    # Healthy probability
    healthy_probability = 1 - failure_probability

    # Prediction based on given threshold
    prediction = int(failure_probability >= classification_threshold)

    return (prediction, failure_probability, healthy_probability)

st.subheader("💡 Engine Health Analysis 💡")

# Predict button
if st.button("Predict Engine Condition"):

    prediction_classification, failure_confidence, healthy_confidence = (predict_engine_condition(input_data, classification_threshold=0.55))

    # Normal running Engine state
    if prediction_classification == 0:

        risk_level = "LOW"
        col1, col2, col3 = st.columns(3)

        with col1:
            st.success(f"✅ Engine is predicted to be in **NORMAL** condition")
        with col2:
            st.success(f"Confidence Level of healthy prediction: **{healthy_confidence:.3%}**")
        with col3:
            st.success(f"Risk Level: **{risk_level}**")

        st.markdown(f"<h4 style='color:green;'>Engine Health: {healthy_confidence:.3%}</h4>", unsafe_allow_html=True)
        st.progress(healthy_confidence)

    else:

        if failure_confidence < 0.65:

            risk_level = "MEDIUM"
            col1, col2, col3 = st.columns(3)

            with col1:
                st.warning(f"**Warning!** Engine **failure risk detected** ⚠️")
            with col2:
                st.warning(f"Confidence Level of failure prediction: **{failure_confidence:.3%}**")
            with col3:
                st.warning(f"Risk Level: **{risk_level}**")

            st.markdown(f"<h4 style='color:orange;'>Failure Risk: {failure_confidence:.3%}</h4>", unsafe_allow_html=True)
            st.progress(failure_confidence)

        else:

            risk_level = "HIGH"
            col1, col2, col3 = st.columns(3)

            with col1:
                st.error(f"**Critical Engine Failure Risk** ❌")
            with col2:
                st.error(f"Confidence Level of failure prediction: **{failure_confidence:.3%}**")
            with col3:
                st.error(f"Risk Level: **{risk_level}**")

            st.markdown(f"<h4 style='color:red;'>Failure Risk: {failure_confidence:.3%}</h4>", unsafe_allow_html=True)
            st.progress(failure_confidence)

# Reset button
def reset_preview_values():

    # Reset preview selection
    st.session_state.show_preview = False
     # Reset sliders
    st.session_state.engine_rpm = engine_rpm_min_value
    st.session_state.lub_oil_pressure = 0.003
    st.session_state.fuel_pressure = 0.003
    st.session_state.coolant_pressure = 0.002
    st.session_state.lub_oil_temp = lub_oil_temp_min_val
    st.session_state.coolant_temp = coolant_temp_min_val

st.button("Reset Values", on_click=reset_preview_values)
