import pandas as pd
import numpy as np

def build_dataset(churn_path, trans_path, supp_path):
    df = pd.read_csv(churn_path)
    
    if trans_path and pd.io.common.file_exists(trans_path):
        trans = pd.read_csv(trans_path)
        t_agg = trans.groupby('CustomerId')['Amount'].agg(['sum', 'count', 'mean']).reset_index()
        t_agg.rename(columns={'sum': 'total_spent', 'count': 'trans_count', 'mean': 'avg_transaction'}, inplace=True)
        df = df.merge(t_agg, on='CustomerId', how='left')
    else:
        df['total_spent'] = 0
        df['trans_count'] = 0
        df['avg_transaction'] = 0
        
    if supp_path and pd.io.common.file_exists(supp_path):
        supp = pd.read_csv(supp_path)
        s_agg = supp.groupby('CustomerId')['SatisfactionScore'].agg(['mean', 'count']).reset_index()
        s_agg.rename(columns={'mean': 'avg_satisfaction', 'count': 'ticket_count'}, inplace=True)
        df = df.merge(s_agg, on='CustomerId', how='left')
    else:
        df['avg_satisfaction'] = 0
        df['ticket_count'] = 0
        
    # Fill NAs
    df.fillna(0, inplace=True)
    
    # Feature Engineering
    df['balance_salary_ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1e-6)
    df['credit_per_age'] = df['CreditScore'] / (df['Age'] + 1e-6)
    df['spending_index'] = df['total_spent'] / (df['EstimatedSalary'] + 1e-6)
    df['complaint_velocity'] = df['ticket_count'] / (df['Tenure'] + 1)
    df['is_high_risk'] = ((df['CreditScore'] < 500) | (df['Balance'] == 0)).astype(int)
    
    # Make columns lowercase to match Pipeline
    df.columns = [c.lower() for c in df.columns]
    
    return df
