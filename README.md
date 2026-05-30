# 💳 AI-Powered Credit Card Fraud Detection System

## 📌 Overview

The AI-Powered Credit Card Fraud Detection System is a Machine Learning application designed to identify fraudulent credit card transactions in real time. The project uses multiple machine learning algorithms and an interactive Streamlit dashboard to detect suspicious activities and assist in fraud prevention.

This project demonstrates the use of supervised learning, anomaly detection, imbalanced data handling, and fraud analytics in a real-world banking scenario.

---

## 🎯 Objectives

* Detect fraudulent credit card transactions.
* Handle highly imbalanced datasets.
* Compare multiple machine learning algorithms.
* Analyze fraud patterns and transaction behavior.
* Deploy an interactive web application using Streamlit.

---

## 📊 Dataset

**Dataset:** Credit Card Fraud Detection Dataset

### Dataset Characteristics

* Total Transactions: 284,807
* Fraudulent Transactions: 492
* Genuine Transactions: 284,315
* Fraud Percentage: 0.1727%

### Features

The dataset contains:

* V1 – V28: PCA-transformed features
* Time: Seconds elapsed between transactions
* Amount: Transaction amount
* Class:

  * 0 → Genuine Transaction
  * 1 → Fraudulent Transaction

The original transaction attributes were anonymized using Principal Component Analysis (PCA) to protect customer privacy.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Streamlit
* Plotly
* Joblib

---

## 🤖 Machine Learning Models

### 1. Logistic Regression

Used as a baseline classification model.

**Results**

* Accuracy: 99.92%
* Precision: 82.89%
* Recall: 64.29%
* F1 Score: 72.41%
* ROC-AUC: 95.73%

---

### 2. Balanced Logistic Regression

Used to improve fraud detection recall on the imbalanced dataset.

**Results**

* Accuracy: 97.55%
* Precision: 6.09%
* Recall: 91.84%
* F1 Score: 11.41%
* ROC-AUC: 97.22%

---

### 3. Random Forest (Best Model)

Selected as the final model because it achieved the best balance between precision and recall.

**Results**

* Accuracy: 99.96%
* Precision: 94.12%
* Recall: 81.63%
* F1 Score: 87.43%
* ROC-AUC: 95.28%

---

### 4. Isolation Forest

Used for anomaly detection.

**Results**

* Accuracy: 99.76%
* Precision: 30.77%
* Recall: 32.65%
* F1 Score: 31.68%

---

## 🏆 Best Model

### Random Forest Classifier

The Random Forest model achieved the best overall performance and was selected for deployment.

### Top Important Features

* V17
* V14
* V12
* V10
* V11
* V16
* V9
* V7
* V4
* V18

---

## 🚀 Application Features

### 📁 CSV Upload Mode

* Upload transaction datasets
* Automatic preprocessing
* Fraud prediction for all transactions
* Fraud analytics dashboard
* Download prediction results

### ✍️ Manual Prediction Mode

Predict individual transactions using the most important features identified by the Random Forest model.

### 📊 Dashboard Analytics

* Total Transactions
* Fraud Transactions
* Fraud Rate
* Fraud Distribution Visualization
* Prediction Confidence Scores

---

## 📂 Project Structure

```text
AI-Credit-Card-Fraud-Detection-System/
│
├── app.py
├── fraud_detection_model.pkl
├── manual_fraud_model.pkl
├── train_manual_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/AI-Credit-Card-Fraud-Detection-System.git
```

Move into the project directory:

```bash
cd AI-Credit-Card-Fraud-Detection-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 💡 Key Concepts Demonstrated

* Fraud Detection
* Imbalanced Dataset Handling
* Classification Algorithms
* Anomaly Detection
* Principal Component Analysis (PCA)
* Feature Importance Analysis
* Model Evaluation Metrics
* Streamlit Deployment

---

## 📈 Future Improvements

* Real-time transaction monitoring
* Advanced fraud risk scoring
* Ensemble learning approaches
* Explainable AI (SHAP/LIME)
* Cloud deployment with CI/CD

---
