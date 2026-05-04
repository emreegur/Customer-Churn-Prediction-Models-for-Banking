import pandas as pd
import numpy as np
import os

# Ensure directories exist
os.makedirs('data/raw', exist_ok=True)

def generate_bank_data(num_records=100000):
    print(f"--- Generating {num_records} smart records ---")
    
    np.random.seed(42)
    customer_ids = np.arange(1000000, 1000000 + num_records)
    
    # Core Features
    age = np.random.normal(40, 12, num_records).clip(18, 90)
    credit_score = np.random.normal(650, 100, num_records).clip(350, 850)
    balance = np.random.normal(60000, 40000, num_records).clip(0, 250000)
    num_products = np.random.randint(1, 5, num_records)
    is_active = np.random.choice([0, 1], num_records, p=[0.4, 0.6])
    tenure = np.random.randint(0, 11, num_records)
    salary = np.random.normal(100000, 45000, num_records).clip(10000, 250000)

    # --- INJECTING LOGIC (The "Smart" part) ---
    # We create a probability of churning based on specific risks
    # Older people, inactive members, and those with only 1 product are higher risk
    churn_prob = (
        (age > 50).astype(int) * 0.30 +          # Age risk
        (is_active == 0).astype(int) * 0.35 +    # Inactivity risk
        (num_products == 1).astype(int) * 0.20 + # Low product stickiness
        (credit_score < 500).astype(int) * 0.15  # Financial stress risk
    )
    
    # Adding some noise so it's not a perfect linear rule (realistic)
    churn_prob += np.random.normal(0, 0.1, num_records)
    exited = (churn_prob > 0.55).astype(int)

    # Main Customer DataFrame
    df = pd.DataFrame({
        'CustomerId': customer_ids,
        'CreditScore': credit_score.astype(int),
        'Age': age.astype(int),
        'Tenure': tenure,
        'Balance': np.round(balance, 2),
        'NumOfProducts': num_products,
        'HasCrCard': np.random.choice([0, 1], num_records),
        'IsActiveMember': is_active,
        'EstimatedSalary': np.round(salary, 2),
        'Exited': exited
    })

    # Save to CSV
    df.to_csv('data/raw/Churn_Modelling.csv', index=False)

    # --- GENERATING AUXILIARY LOGS ---
    # 1. Transaction Logs (1 million rows)
    num_transactions = 1000000
    transactions = pd.DataFrame({
        'CustomerId': np.random.choice(customer_ids, size=num_transactions),
        'Amount': np.random.uniform(5, 5000, num_transactions),
        'Category': np.random.choice(['Retail', 'Utility', 'Entertainment', 'Investment'], num_transactions)
    })
    transactions.to_csv('data/raw/transaction_logs.csv', index=False)

    # 2. Support Logs (80,000 rows)
    num_support = 80000
    support = pd.DataFrame({
        'CustomerId': np.random.choice(customer_ids, size=num_support),
        'SatisfactionScore': np.random.randint(1, 6, num_support),
        'ResolutionTime': np.random.randint(1, 14, num_support)
    })
    support.to_csv('data/raw/support_logs.csv', index=False)

    print("Successfully created main dataset and auxiliary logs.")

if __name__ == "__main__":
    generate_bank_data()