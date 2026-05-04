from src.ingestion import DataIngestor

def show_me_the_columns():
    ingestor = DataIngestor()
    # Loading data and performing all feature engineering steps
    df = ingestor.load_data()
    
    # Remove 'exited' as it is the target variable, 
    # because models only use the rest as input.
    features = df.drop(columns=['exited']).columns.tolist()
    
    print("\n" + "="*50)
    print(f"TOTAL FEATURES USED BY MODELS: {len(features)}")
    print("="*50)
    
    for i, col in enumerate(features, 1):
        print(f"{i}. {col}")
    
    print("="*50)

if __name__ == "__main__":
    show_me_the_columns()