import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from sklearn.preprocessing import StandardScaler

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="AI Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ======================================
# LOAD MODELS
# ======================================

full_model = joblib.load("fraud_detection_model.pkl")
manual_model = joblib.load("manual_fraud_model.pkl")

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("💳 Fraud Detection System")

mode = st.sidebar.radio(
    "Select Mode",
    ["📁 Upload CSV", "✍️ Manual Prediction"]
)

st.sidebar.markdown("---")

st.sidebar.info("""
### Project Information

Dataset: Credit Card Fraud Detection

Algorithms:
- Logistic Regression
- Random Forest
- Isolation Forest

Best Model:
Random Forest

Performance:
- Accuracy: 99.96%
- Precision: 94.12%
- Recall: 81.63%
- F1 Score: 87.43%
""")

# ======================================
# TITLE
# ======================================

st.title("💳 AI-Powered Credit Card Fraud Detection")

st.markdown(
    "Detect fraudulent credit card transactions using Machine Learning."
)

# ======================================
# CSV UPLOAD MODE
# ======================================

if mode == "📁 Upload CSV":

    uploaded_file = st.file_uploader(
        "Upload Credit Card Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        if st.button("🚀 Predict Fraud Transactions"):

            prediction_df = df.copy()

            # Remove target column if present
            if "Class" in prediction_df.columns:
                prediction_df.drop(
                    columns=["Class"],
                    inplace=True
                )

            # Preprocessing
            scaler = StandardScaler()

            prediction_df["scaled_amount"] = scaler.fit_transform(
                prediction_df["Amount"].values.reshape(-1, 1)
            )

            prediction_df["scaled_time"] = scaler.fit_transform(
                prediction_df["Time"].values.reshape(-1, 1)
            )

            prediction_df.drop(
                columns=["Amount", "Time"],
                inplace=True
            )

            predictions = full_model.predict(prediction_df)

            result_df = df.copy()
            result_df["Prediction"] = predictions

            fraud_count = (predictions == 1).sum()
            genuine_count = (predictions == 0).sum()

            fraud_rate = (
                fraud_count / len(predictions)
            ) * 100

            st.subheader("Prediction Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                len(result_df)
            )

            col2.metric(
                "Fraud Transactions",
                fraud_count
            )

            col3.metric(
                "Fraud Rate",
                f"{fraud_rate:.4f}%"
            )

            fig = px.pie(
                values=[fraud_count, genuine_count],
                names=["Fraud", "Genuine"],
                title="Fraud Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Prediction Results")

            st.dataframe(
                result_df.head(100)
            )

            csv = result_df.to_csv(
                index=False
            )

            st.download_button(
                label="📥 Download Results CSV",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )

# ======================================
# MANUAL PREDICTION MODE
# ======================================

elif mode == "✍️ Manual Prediction":

    st.subheader("Enter Important Transaction Features")

    col1, col2 = st.columns(2)

    with col1:

        V17 = st.number_input("V17", value=0.0)
        V14 = st.number_input("V14", value=0.0)
        V12 = st.number_input("V12", value=0.0)
        V10 = st.number_input("V10", value=0.0)
        V11 = st.number_input("V11", value=0.0)

    with col2:

        V16 = st.number_input("V16", value=0.0)
        V9 = st.number_input("V9", value=0.0)
        V7 = st.number_input("V7", value=0.0)
        V4 = st.number_input("V4", value=0.0)
        V18 = st.number_input("V18", value=0.0)

    if st.button("🔍 Predict Transaction"):

        sample = pd.DataFrame(
            [[
                V17,
                V14,
                V12,
                V10,
                V11,
                V16,
                V9,
                V7,
                V4,
                V18
            ]],
            columns=[
                "V17",
                "V14",
                "V12",
                "V10",
                "V11",
                "V16",
                "V9",
                "V7",
                "V4",
                "V18"
            ]
        )

        prediction = manual_model.predict(sample)[0]
        probability = manual_model.predict_proba(sample)[0]

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "🚨 Fraudulent Transaction Detected"
            )

        else:

            st.success(
                "✅ Genuine Transaction"
            )

        st.subheader("Prediction Confidence")

        col1, col2 = st.columns(2)

        col1.metric(
            "Fraud Probability",
            f"{probability[1] * 100:.2f}%"
        )

        col2.metric(
            "Genuine Probability",
            f"{probability[0] * 100:.2f}%"
        )

        fig = px.bar(
            x=["Genuine", "Fraud"],
            y=[
                probability[0] * 100,
                probability[1] * 100
            ],
            labels={
                "x": "Class",
                "y": "Probability (%)"
            },
            title="Prediction Confidence"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ======================================
# FOOTER
# ======================================

st.markdown("---")

st.caption(
    "Built using Streamlit, Scikit-Learn, Random Forest, Logistic Regression and Isolation Forest."
)