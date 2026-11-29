
import streamlit as st
import pandas as pd
import joblib

# Load trained ML model
data = joblib.load("repairsense_model.pkl")

model = data["model"]
features = data["features"]

# Page configuration
st.set_page_config(
    page_title="RepairSense AI",
    page_icon="⚙️",
    layout="wide"
)

# Application title
st.title("⚙️ RepairSense AI")
st.subheader("AI-Powered Predictive Maintenance System")

st.write(
    "Predict machine failures using Machine Learning."
)

st.divider()

# Machine sensor inputs
st.header("Machine Sensor Information")

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=500,
        max_value=5000,
        value=1500
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=100
    )

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

# Prepare input data
input_values = {
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
    "Type_L": int(machine_type == "L"),
    "Type_M": int(machine_type == "M")
}

input_df = pd.DataFrame(
    [[input_values.get(f, 0) for f in features]],
    columns=features
)

st.divider()

# Prediction button
if st.button("Predict Machine Failure", type="primary"):

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.header("Prediction Result")

    st.metric(
        "Estimated Failure Score",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("⚠️ Machine Failure Predicted")

        st.warning(
            "Recommendation: Inspect the machine, "
            "check tool wear, temperature and torque."
        )

    else:
        st.success("✅ No Machine Failure Predicted")

        st.info(
            "Recommendation: Continue routine "
            "maintenance and monitor sensor values."
        )

    st.caption(
        "This is a model-based prediction, not a confirmed "
        "physical diagnosis. Inspect the machine before taking action."
    )
