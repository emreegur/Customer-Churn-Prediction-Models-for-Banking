import os
import warnings 
warnings.filterwarnings("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'
import optuna
# 2. Hide "Trial X finished" logs from Optuna after each trial
# Shows only critical errors, doesn't clutter the terminal.


import joblib
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

class ChurnTrainerNN:
    def __init__(self, df):
        self.df = df
        self.target = 'exited'
        self.X = df.drop(columns=[self.target])
        self.y = df[self.target]

    def get_preprocessor(self):
        numeric_features = self.X.select_dtypes(include=['int64', 'float64']).columns
        return ColumnTransformer(transformers=[('num', StandardScaler(), numeric_features)])

    def objective(self, trial):
        # Parametre isimlerini MLPClassifier'ın beklediği hale getirdik
        params = {
            'hidden_layer_sizes': trial.suggest_categorical('hidden_layer_sizes', [(64, 32), (100,), (50, 25)]),
            'alpha': trial.suggest_float('alpha', 1e-5, 1e-2),
            'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
            'max_iter': trial.suggest_int('max_iter', 400, 400) # best_params içinde gelmesi için suggest ettik
        }
        
        clf = MLPClassifier(**params, random_state=42)
        pipeline = ImbPipeline(steps=[
            ('preprocessor', self.get_preprocessor()),
            ('smote', SMOTE(random_state=42)),
            ('classifier', clf)
        ])
        
        return cross_val_score(pipeline, self.X, self.y, cv=3, scoring='precision', n_jobs=-1).mean()

    def run_optimization(self, n_trials=10):
        print(f"--- Optimizing Neural Network for Precision ({n_trials} trials) ---")
        study = optuna.create_study(direction='maximize')
        study.optimize(self.objective, n_trials=n_trials)
        print(f"Best Precision Found (NN): {study.best_value:.4f}")
        return study.best_params

    def train_final_model(self, best_params):
        print("--- Training Final Neural Network ---")
        # best_params now directly contains MLPClassifier parameters
        clf = MLPClassifier(**best_params, random_state=42)
        pipeline = ImbPipeline(steps=[
            ('preprocessor', self.get_preprocessor()),
            ('smote', SMOTE(random_state=42)),
            ('classifier', clf)
        ])
        pipeline.fit(self.X, self.y)
        os.makedirs('models', exist_ok=True)
        joblib.dump(pipeline, 'models/nn_model.pkl')
        return pipeline