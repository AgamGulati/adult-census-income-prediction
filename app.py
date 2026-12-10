
import streamlit as st
import joblib
import pandas as pd

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Annual Income Prediction",
    page_icon="💰",
    layout="wide"
)

# --------------------------------------------------
# LOAD TRAINED MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifact():
    artifact = joblib.load("income_prediction_pipeline.pkl")
    return artifact["model"], artifact["preprocessor"]


try:
    model, preprocessor = load_artifact()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("💰 Annual Income Prediction")

st.write(
    "Predict whether an individual's annual income "
    "is above or below $50,000 using Machine Learning."
)

st.caption(
    "Powered by Gradient Boosting trained on the "
    "Adult Census Income dataset."
)

st.divider()

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.subheader("Enter Individual Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=17,
        max_value=90,
        value=30
    )

    workclass = st.selectbox(
        "Workclass",
        [
            "Private",
            "Self-emp-not-inc",
            "Local-gov",
            "State-gov",
            "Self-emp-inc",
            "Federal-gov",
            "Without-pay",
            "Never-worked"
        ]
    )

    education = st.selectbox(
        "Education",
        [
            "Bachelors",
            "HS-grad",
            "11th",
            "Masters",
            "9th",
            "Some-college",
            "Assoc-acdm",
            "Assoc-voc",
            "7th-8th",
            "Doctorate",
            "Prof-school",
            "5th-6th",
            "10th",
            "1st-4th",
            "Preschool",
            "12th"
        ]
    )

    education_num = st.slider(
        "Education Number",
        min_value=1,
        max_value=16,
        value=10
    )

    marital_status = st.selectbox(
        "Marital Status",
        [
            "Married-civ-spouse",
            "Married-AF-spouse",
            "Divorced",
            "Never-married",
            "Separated",
            "Widowed",
            "Married-spouse-absent"
        ]
    )

    occupation = st.selectbox(
        "Occupation",
        [
            "Tech-support",
            "Craft-repair",
            "Other-service",
            "Sales",
            "Exec-managerial",
            "Prof-specialty",
            "Handlers-cleaners",
            "Machine-op-inspct",
            "Adm-clerical",
            "Farming-fishing",
            "Transport-moving",
            "Priv-house-serv",
            "Protective-serv",
            "Armed-Forces"
        ]
    )

with col2:

    relationship = st.selectbox(
        "Relationship",
        [
            "Wife",
            "Own-child",
            "Husband",
            "Not-in-family",
            "Other-relative",
            "Unmarried"
        ]
    )

    race = st.selectbox(
        "Race",
        [
            "White",
            "Black",
            "Asian-Pac-Islander",
            "Amer-Indian-Eskimo",
            "Other"
        ]
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    capital_gain = st.number_input(
        "Capital Gain",
        min_value=0,
        value=0
    )

    capital_loss = st.number_input(
        "Capital Loss",
        min_value=0,
        value=0
    )

    hours_per_week = st.slider(
        "Hours per Week",
        min_value=1,
        max_value=99,
        value=40
    )

    native_country = st.selectbox(
        "Native Country",
        [
            "United-States",
            "India",
            "Mexico",
            "Philippines",
            "Germany",
            "Canada",
            "England",
            "Cuba",
            "Jamaica",
            "Other"
        ]
    )

    fnlwgt = st.number_input(
        "Final Weight (fnlwgt)",
        min_value=1,
        value=200000
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.divider()

if st.button(
    "Predict Income",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "age": age,
        "workclass": workclass,
        "fnlwgt": fnlwgt,
        "education": education,
        "education-num": education_num,
        "marital-status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital-gain": capital_gain,
        "capital-loss": capital_loss,
        "hours-per-week": hours_per_week,
        "native-country": native_country
    }])

    try:

        # Apply training-time preprocessing
        processed_input = preprocessor.transform(input_data)

        # Generate prediction and probabilities
        prediction = model.predict(processed_input)[0]

        probabilities = model.predict_proba(
            processed_input
        )[0]

        st.subheader("Prediction Result")

        if prediction == 1:

            st.success(
                "Predicted Income: Above $50K"
            )

        else:

            st.info(
                "Predicted Income: $50K or Below"
            )

        # Display probabilities
        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Probability of Income <=50K",
                f"{probabilities[0] * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Probability of Income >50K",
                f"{probabilities[1] * 100:.2f}%"
            )

        st.progress(float(probabilities[1]))

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational ML project using the Adult Census "
    "Income dataset. Predictions are estimates and "
    "should not be used for financial or employment decisions."
)
