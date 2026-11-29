# RepairSense AI – Predictive Machine Maintenance System

## 1. Project Overview

RepairSense AI is an AI-powered predictive maintenance system that predicts possible machine failures using sensor data and Machine Learning.

The system analyzes machine parameters such as air temperature, process temperature, rotational speed, torque, and tool wear to estimate the probability of machine failure.

## 2. Problem Statement

Unexpected machine failures can cause production delays, equipment damage, and increased maintenance costs.

Traditional maintenance methods may not identify failures early. RepairSense AI helps predict potential failures using machine sensor data.

## 3. Objectives

- Predict possible machine failures using Machine Learning.
- Analyze machine sensor readings.
- Estimate machine failure probability.
- Provide maintenance recommendations.
- Display machine analytics through an interactive dashboard.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Plotly
- Joblib
- Google Colab
- GitHub

## 5. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

The dataset contains 10,000 machine records with sensor readings and machine failure information.

## 6. Machine Learning Workflow

1. Dataset Collection
2. Data Preprocessing
3. Exploratory Data Analysis
4. Feature Selection
5. Encoding Categorical Data
6. Train-Test Split
7. Random Forest Model Training
8. Model Evaluation
9. Model Saving
10. Streamlit Application Development

## 7. Features

- Machine failure prediction
- Failure probability estimation
- Sensor data input
- Maintenance recommendations
- Interactive dashboard
- Machine failure analytics

## 8. Live Demo
(https://repairsense-ai-tryxubziyc7ytyb5b4rc5w.streamlit.app/)

## 9. Project Structure

```text
RepairSense-AI/
│
├── app.py
├── repairsense_model.pkl
├── ai4i2020.csv
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 11. Future Enhancements

- Real-time sensor monitoring
- Advanced failure prediction models
- Maintenance scheduling
- Email alerts for potential machine failures
- IoT integration

## 12. Disclaimer

RepairSense AI is an educational predictive maintenance project. Its predictions are estimates based on the available dataset and should not replace professional equipment inspection.

## 13. Author

Developed as a Final AI and Machine Learning Project.
