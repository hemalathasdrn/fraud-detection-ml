# 💳 Financial Transaction Fraud Detection using Machine Learning

## 📌 Project Overview

This project predicts whether a financial transaction is **Fraudulent** or **Genuine** using Machine Learning. The model is trained on transaction data and deployed using **Streamlit** to provide an interactive web application for real-time predictions.

---

## 🎯 Problem Statement

Financial fraud causes significant losses to businesses and customers. Detecting fraudulent transactions quickly and accurately is essential to minimize financial risk.

This project develops a machine learning model capable of identifying potentially fraudulent financial transactions based on transaction attributes.

---

## 📊 Dataset

The dataset contains financial transaction records with information such as:

- Transaction Type
- Transaction Amount
- Account Balances
- Sender Information
- Receiver Information
- Fraud Label

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Matplotlib
- Seaborn

---

## ✨ Features

- Predicts fraudulent and genuine financial transactions
- Interactive Streamlit web application
- XGBoost machine learning model
- Tuned decision threshold for improved fraud detection
- Real-time fraud probability prediction
- User-friendly interface

---

## ⚙️ Machine Learning Pipeline

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- One-Hot Encoding
- Train-Test Split
- XGBoost Classification Model
- Threshold Tuning
- Model Evaluation
- Streamlit Deployment

---

## 📈 Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC

A tuned probability threshold was used to improve fraud detection performance.

---

## 🚀 Streamlit Application

The web application allows users to:

- Select Transaction Type
- Enter Transaction Details
- Predict Fraud or Genuine Transaction
- View Fraud Probability
- Display Prediction Threshold

---

## 📂 Project Structure

```
fraud-detection-ml/
│
├── models/
│   ├── fraud_xgb_model.pkl
│   ├── type_encoder.pkl
│   ├── feature_names.pkl
│   ├── num_cols.pkl
│   └── best_threshold.pkl
│
├── app.py
├── Fraud_Detection_Analysis.ipynb
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/hemalathasdrn/fraud-detection-ml.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 📸 Application Preview

*(Screenshots will be added after deployment.)*

---

## 🔮 Future Improvements

- SHAP Explainability
- Model Monitoring
- Database Integration
- Cloud Deployment
- API Integration

---
