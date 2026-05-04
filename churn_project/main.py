from prefect import task, flow
from src.ingestion import DataIngestor
from src.train import ChurnTrainerNN
from src.evaluate import ChurnEvaluator
from sklearn.model_selection import train_test_split
import sys

@task(name="Ingest Data", retries=2)
def load_and_engineer():
    return DataIngestor().load_data()

@task(name="Train NN Model")
def train_nn(train_df):
    trainer = ChurnTrainerNN(train_df)
    best_params = trainer.run_optimization(n_trials=10)
    return trainer.train_final_model(best_params)

@task(name="Sniper Evaluation")
def evaluate_nn(model, test_df):
    evaluator = ChurnEvaluator(model)
    threshold = evaluator.find_threshold_for_precision(test_df, target_precision=0.90)
    evaluator.evaluate(test_df, threshold=threshold, model_name='nn_honest')

@flow(name="NN Churn Pipeline")
def run_nn_pipeline():
    df = load_and_engineer()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['exited'])
    nn_model = train_nn(train_df)
    evaluate_nn(nn_model, test_df)

if __name__ == "__main__":
    run_nn_pipeline()