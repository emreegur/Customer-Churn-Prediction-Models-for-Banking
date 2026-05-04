import pandas as pd
import numpy as np

class DataIngestor:
    def __init__(self, raw_path="data/raw/"):
        self.raw_path = raw_path

    def load_data(self):
        print("--- Ingesting Siloed Data Sources ---")
        
        # 1. Load Main Customer Data
        main_df = pd.read_csv(f"{self.raw_path}Churn_Modelling.csv")
        main_df.columns = [col.lower() for col in main_df.columns]

        # 2. Process Transaction Logs (Aggregation)
        trans_df = pd.read_csv(f"{self.raw_path}transaction_logs.csv")
        trans_df.columns = [col.lower() for col in trans_df.columns]
        
        trans_agg = trans_df.groupby('customerid').agg(
            total_spent=('amount', 'sum'),
            trans_count=('amount', 'count'),
            avg_transaction=('amount', 'mean')
        ).reset_index()

        # 3. Process Support Logs (Customer Satisfaction)
        supp_df = pd.read_csv(f"{self.raw_path}support_logs.csv")
        supp_df.columns = [col.lower() for col in supp_df.columns]
        
        supp_agg = supp_df.groupby('customerid').agg(
            avg_satisfaction=('satisfactionscore', 'mean'),
            ticket_count=('satisfactionscore', 'count')
        ).reset_index()

        # --- MERGING DATA ---
        df = main_df.merge(trans_agg, on='customerid', how='left')
        df = df.merge(supp_agg, on='customerid', how='left')

        # Fill NaNs for customers with no transactions or tickets
        fill_values = {
            'total_spent': 0, 'trans_count': 0, 'avg_transaction': 0,
            'ticket_count': 0, 'avg_satisfaction': 3 # Neutral satisfaction
        }
        df = df.fillna(value=fill_values)

        # --- FEATURE ENGINEERING ---
        df = self.feature_engineering(df)

        # Drop ID-like columns that won't help the model
        drop_cols = ['customerid']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        print(f"Data ready for training. Total records: {len(df)}")
        return df

    def feature_engineering(self, df):
        print("--- Engineering Advanced Features ---")
        
        # 1. Financial Ratios
        df['balance_salary_ratio'] = df['balance'] / (df['estimatedsalary'] + 1)
        df['credit_per_age'] = df['creditscore'] / (df['age'] + 1)
        
        # 2. Behavioral Signals
        # Spending velocity: How much they spend relative to their salary
        df['spending_index'] = df['total_spent'] / (df['estimatedsalary'] + 1)
        
        # Complaint intensity: Tickets per year of tenure
        df['complaint_velocity'] = df['ticket_count'] / (df['tenure'] + 1)
        
        # High Risk Flag: Inactive members with low satisfaction
        df['is_high_risk'] = ((df['avg_satisfaction'] < 3) & (df['isactivemember'] == 0)).astype(int)
        
        return df