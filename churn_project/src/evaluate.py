import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, precision_recall_curve
import os

class ChurnEvaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, df, target='exited', threshold=0.5, model_name='nn_honest'):
        X = df.drop(columns=[target])
        y_true = df[target]
        y_probs = self.model.predict_proba(X)[:, 1]
        y_pred = (y_probs >= threshold).astype(int)

        report = classification_report(y_true, y_pred)
        print(f"\n--- {model_name.upper()} Report (Threshold: {threshold:.4f}) ---")
        print(report)
        
        os.makedirs('models', exist_ok=True)
        with open(f'models/{model_name}_results.txt', 'w') as f:
            f.write(report)
        
        # PLOT ONLY IF MODEL HAS IT (NN doesn't have feature_importances_)
        self.plot_importance(X, model_name)

    def find_threshold_for_precision(self, df, target_precision=0.90):
        X = df.drop(columns=['exited'])
        y_true = df['exited']
        y_probs = self.model.predict_proba(X)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
        
        idx = np.where(precisions >= target_precision)[0]
        if len(idx) > 0:
            return thresholds[idx[0]]
        return thresholds[np.argmax(precisions)]

    def plot_importance(self, X, model_name):
        clf = self.model.named_steps['classifier']
        
        # Added check because NN models don't have this attribute
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
            feature_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x='Importance', y='Feature', data=feature_df.head(10))
            plt.title(f'Top 10 Features - {model_name}')
            plt.savefig(f'models/{model_name}_importance.png')
        else:
            print(f"Note: feature_importances_ cannot be plotted for {model_name} (NN), this is not an error.")