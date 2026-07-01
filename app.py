import streamlit as st
import pandas as pd
import joblib

# Load saved model data
model_data = joblib.load("lead_scoring_model.pkl")

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numerical_features = model_data["numerical_features"]
categorical_features = model_data["categorical_features"]

# Page title
st.title("Lead Scoring Prediction App")

st.write("This app predicts whether a lead is likely to convert into a customer.")

# Load dataset to get dropdown values
df = pd.read_csv("Lead Scoring.csv")
df = df.replace("Select", pd.NA)

# User inputs
st.header("Enter Lead Information")

lead_origin = st.selectbox(
    "Lead Origin",
    sorted(df["Lead Origin"].dropna().unique())
)

lead_source = st.selectbox(
    "Lead Source",
    sorted(df["Lead Source"].dropna().unique())
)

do_not_email = st.selectbox(
    "Do Not Email",
    sorted(df["Do Not Email"].dropna().unique())
)

total_visits = st.number_input(
    "Total Visits",
    min_value=0.0,
    value=2.0
)

time_spent = st.number_input(
    "Total Time Spent on Website",
    min_value=0.0,
    value=500.0
)

page_views = st.number_input(
    "Page Views Per Visit",
    min_value=0.0,
    value=2.0
)

last_activity = st.selectbox(
    "Last Activity",
    sorted(df["Last Activity"].dropna().unique())
)

occupation = st.selectbox(
    "Current Occupation",
    sorted(df["What is your current occupation"].dropna().unique())
)

free_copy = st.selectbox(
    "A free copy of Mastering The Interview",
    sorted(df["A free copy of Mastering The Interview"].dropna().unique())
)

# Prediction button
if st.button("Predict Lead Conversion"):

    # Create input dataframe
    input_data = pd.DataFrame({
        "Lead Origin": [lead_origin],
        "Lead Source": [lead_source],
        "Do Not Email": [do_not_email],
        "TotalVisits": [total_visits],
        "Total Time Spent on Website": [time_spent],
        "Page Views Per Visit": [page_views],
        "Last Activity": [last_activity],
        "What is your current occupation": [occupation],
        "A free copy of Mastering The Interview": [free_copy]
    })

    # Encode categorical columns
    input_encoded = pd.get_dummies(input_data, columns=categorical_features, drop_first=True)

    # Match training columns
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Scale numerical features
    input_encoded[numerical_features] = scaler.transform(input_encoded[numerical_features])

    # Make prediction
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    lead_score = probability * 100

    # Display results
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("The lead is likely to convert.")
    else:
        st.error("The lead is not likely to convert.")

    st.write("Lead Score:", round(lead_score, 2), "%")