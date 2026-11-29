
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Load trained model
data = joblib.load("repairsense_model.pkl")
model = data["model"]
features = data["features"]

# Page setup
st.set_page_config(
    page_title="RepairSense AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ RepairSense AI")
st.caption("AI-Powered Predictive Maintenance System")

st.divider()

# Sidebar
st.sidebar.title("Machine Control Panel")
st.sidebar.info("Enter machine sensor readings")

# Sensor inputs
air_temp = st.sidebar.number_input(
    "Air Temperature (K)", 250.0, 350.0, 300.0
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)", 250.0, 400.0, 310.0
)

speed = st.sidebar.number_input(
    "Rotational Speed (rpm)", 500, 5000, 1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)", 0.0, 100.0, 40.0
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (min)", 0, 300, 100
)

machine_type = st.sidebar.selectbox(
    "Machine Type", ["L", "M", "H"]
)

# Prepare input
values = {
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
    "Type_L": int(machine_type == "L"),
    "Type_M": int(machine_type == "M")
}

input_df = pd.DataFrame(
    [[values.get(f, 0) for f in features]],
    columns=features
)

# Dashboard
st.header("Machine Monitoring Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("Temperature", f"{air_temp} K")
col2.metric("Machine Speed", f"{speed} rpm")
col3.metric("Tool Wear", f"{tool_wear} min")

st.divider()

# Prediction
st.subheader("Machine Failure Prediction")

if st.button("Analyze Machine", type="primary"):

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.metric(
        "Estimated Failure Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("⚠️ Potential Machine Failure Detected")

        st.warning(
            "Recommended Action: Arrange machine inspection "
            "and check temperature, torque and tool wear."
        )

    else:
        st.success("✅ No Failure Predicted")

        st.info(
            "Recommended Action: Continue routine monitoring."
        )

    st.caption(
        "Model output is an estimate, not a confirmed diagnosis."
    )

    # Sensor chart
    chart_data = pd.DataFrame({
        "Sensor": [
            "Air Temperature",
            "Process Temperature",
            "Speed",
            "Torque",
            "Tool Wear"
        ],
        "Value": [
            air_temp,
            process_temp,
            speed,
            torque,
            tool_wear
        ]
    })

    fig = px.bar(
        chart_data,
        x="Sensor",
        y="Value",
        title="Machine Sensor Readings"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("About RepairSense AI")

st.write(
    "RepairSense AI uses a Random Forest Machine Learning "
    "model to estimate industrial machine failure risk "
    "from sensor readings."
)

