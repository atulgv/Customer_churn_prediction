import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# ---------------------------------------
# LOAD MODEL
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "best_churn_model.pkl"
    )

    feature_names = joblib.load(
        BASE_DIR / "feature_names.pkl"
    )

    return model, feature_names


try:
    model, feature_names = load_model()

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ---------------------------------------
# APP HEADER
# ---------------------------------------

st.title("🏦 Bank Customer Churn Prediction")

st.markdown(
    """
    Predict whether a bank customer is likely to
    discontinue banking services using machine learning.
    
    Enter customer information below to generate
    a churn prediction.
    """
)

st.divider()

# ---------------------------------------
# INPUT FORM
# ---------------------------------------

st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=0,
            max_value=1000,
            value=650,
            step=1
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35,
            step=1
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=50,
            value=5,
            step=1
        )

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

        products_number = st.number_input(
            "Number of Bank Products",
            min_value=1,
            max_value=10,
            value=2,
            step=1
        )

    with col2:

        country = st.selectbox(
            "Country",
            ["France", "Germany", "Spain"]
        )

        credit_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Active Member?",
            ["Yes", "No"]
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# ---------------------------------------
# PREDICTION
# ---------------------------------------

if submitted:

    # Gender encoding
    # IMPORTANT: Match training encoding
    gender_encoded = 1 if gender == "Male" else 0

    # Binary feature encoding
    credit_card_encoded = (
        1 if credit_card == "Yes" else 0
    )

    active_member_encoded = (
        1 if active_member == "Yes" else 0
    )

    # Country encoding
    country_germany = (
        1 if country == "Germany" else 0
    )

    country_spain = (
        1 if country == "Spain" else 0
    )

    # Prepare input dictionary
    input_data = {
        "credit_score": credit_score,
        "gender": gender_encoded,
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products_number,
        "credit_card": credit_card_encoded,
        "active_member": active_member_encoded,
        "estimated_salary": estimated_salary,
        "country_Germany": country_germany,
        "country_Spain": country_spain
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Verify feature compatibility
    expected = list(feature_names)

    missing = set(expected) - set(input_df.columns)
    extra = set(input_df.columns) - set(expected)

    if missing or extra:
        st.error(
            f"Feature mismatch. "
            f"Missing: {missing}, Extra: {extra}"
        )
        st.stop()

    # Match training feature order
    input_df = input_df[expected]

    # Predict
    prediction = model.predict(input_df)[0]

    # Get probability for Class 1
    churn_index = list(model.classes_).index(1)

    probability = model.predict_proba(
        input_df
    )[0][churn_index]

    # -----------------------------------
    # DISPLAY RESULTS
    # -----------------------------------

    st.divider()

    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == 1:
            st.error(
                "⚠️ Customer is predicted to churn"
            )
        else:
            st.success(
                "✅ Customer is predicted to stay"
            )

    with result_col2:

        st.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "The probability is a model estimate, "
        "not a guarantee of customer behavior."
    )

    # Risk level
    st.subheader("Customer Risk Assessment")

    if probability < 0.30:

        st.success("Low Churn Risk")

    elif probability < 0.60:

        st.warning("Moderate Churn Risk")

    else:

        st.error("High Churn Risk")

    