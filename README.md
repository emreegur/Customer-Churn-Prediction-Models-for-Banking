# 🏦 Banking Customer Churn Prediction & Model Selector

A comprehensive decision-support system designed to evaluate and compare multiple machine learning models for customer churn prediction in the banking sector. This tool allows business stakeholders to analyze model performance not just by technical metrics (Precision/Recall), but by actual financial impact based on custom business parameters.

![Main Dashboard](assets/dashboard_main.png)

## 📸 Strategic Previews

### 🚀 1. Unlimited Budget / Low CPR Strategy
Focuses on maximum recall to retain as many customers as possible, regardless of campaign cost.
![Unlimited Budget Strategy](assets/strategy_unlimited.png)

### ⚖️ 2. Balanced Strategy
The middle ground, optimizing for both retention and cost-efficiency.
![Balanced Strategy](assets/strategy_balanced.png)

### 💰 3. Budget Friendly / High CPR Strategy
Conservative approach focused on high precision to avoid wasting budget on low-risk customers.
![Budget Friendly Strategy](assets/strategy_budget.png)

## ✨ Features

-   **Multi-Model Evaluation:** Compare Neural Networks (MLP), XGBoost, Random Forest, and Decision Trees.
-   **Financial Impact Analysis:** Calculate expected costs and savings based on:
    -   Campaign budget per customer.
    -   Financial loss per churned customer.
    -   Total customer base scaling.
-   **Model Download:** Export the trained `.pkl` models directly from the interface.
-   **Strategy Assistant:** Quick-select buttons for Aggressive, Balanced, or Conservative retention strategies.
-   **Modern UI:** A sleek, glassmorphic dashboard built with vanilla HTML/CSS/JS.

## 🛠️ Tech Stack

-   **Backend:** FastAPI (Python 3.10)
-   **Frontend:** Vanilla JS, CSS3, HTML5
-   **Machine Learning:** Scikit-learn, XGBoost, Joblib, Pandas, Numpy

## 🚀 Getting Started

### 1. Prerequisites
-   Python 3.10 or higher.

### 2. Installation

Clone the repository and install the dependencies:

```bash
cd backend
pip install -r requirements.txt
```

### 3. Running the Project

#### Start the Backend Server:
```bash
# Inside the backend directory
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

#### Start the Frontend Server:
You can use any static file server. For example, using Python's built-in server:
```bash
# Inside the frontend directory
python3 -m http.server 5500
```

Access the application at [http://localhost:5500](http://localhost:5500).

## 📊 Dataset & Models

-   **Dataset:** Uses a modified Banking Churn dataset with additional features like `transaction_logs` and `support_logs`.
-   **Models:**
    -   `nn_model.pkl`: Neural Network (MLP) optimized for 70% Precision.
    -   `xgb_smote_model.pkl`: XGBoost trained with SMOTE for imbalanced classes.
    -   `rf_precision_model.pkl`: Random Forest focused on high-precision conservative strategy.
    -   Various Decision Trees optimized for different Recall/Precision thresholds.

## 📝 License

This project is for educational and showcase purposes.
