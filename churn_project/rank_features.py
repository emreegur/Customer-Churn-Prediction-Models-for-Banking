import joblib
import pandas as pd
from src.ingestion import DataIngestor

def rank_my_features(model_path, model_name):
    # 1. Prepare Data and Column Names
    ingestor = DataIngestor()
    df = ingestor.load_data()
    feature_names = df.drop(columns=['exited']).columns.tolist()

    # 2. Load Model
    model_pipeline = joblib.load(model_path)
    
    # Extracting only the classifier part from the pipeline
    classifier = model_pipeline.named_steps['classifier']
    importances = classifier.feature_importances_

    # 3. Match Columns with Importance Values and Sort
    feature_rank = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    print(f"\n--- {model_name} FEATURE RANKING ---")
    for i, (idx, row) in enumerate(feature_rank.iterrows(), 1):
        print(f"{i}. {row['Feature']} ({row['Importance']:.4f})")

if __name__ == "__main__":
    # You can check the feature importance ranking of any model here
    rank_my_features('models/dt0.75.080_churn_model.pkl', 'DECISION TREE BALANCED')
    rank_my_features('models/dt0.650.91_churn_model.pkl', 'DECISION TREE AGGRESSIVE')
    rank_my_features('models/xgb_smote_model.pkl', 'XGBOOST BALANCED')
    rank_my_features('models/rf_precision_model.pkl', 'RANDOM FOREST')