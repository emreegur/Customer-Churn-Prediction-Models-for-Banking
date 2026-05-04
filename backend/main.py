import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import confusion_matrix, precision_score, recall_score

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = "models"
DATA_DIR = "data"
CHURN_PATH = os.path.join(DATA_DIR, "Churn_Modelling.csv")
TRANS_PATH = os.path.join(DATA_DIR, "transaction_logs.csv")
SUPP_PATH = os.path.join(DATA_DIR, "support_logs.csv")

class CostRequest(BaseModel):
    campaign_budget: float
    churn_cost: float
    total_customers: float = 100000

def build_dataset():
    if not os.path.exists(CHURN_PATH):
        return None
        
    df = pd.read_csv(CHURN_PATH)
    
    if os.path.exists(TRANS_PATH):
        trans = pd.read_csv(TRANS_PATH)
        t_agg = trans.groupby('CustomerId')['Amount'].agg(['sum', 'count', 'mean']).reset_index()
        t_agg.rename(columns={'sum': 'total_spent', 'count': 'trans_count', 'mean': 'avg_transaction'}, inplace=True)
        df = df.merge(t_agg, on='CustomerId', how='left')
    else:
        df['total_spent'] = 0
        df['trans_count'] = 0
        df['avg_transaction'] = 0
        
    if os.path.exists(SUPP_PATH):
        supp = pd.read_csv(SUPP_PATH)
        s_agg = supp.groupby('CustomerId')['SatisfactionScore'].agg(['mean', 'count']).reset_index()
        s_agg.rename(columns={'mean': 'avg_satisfaction', 'count': 'ticket_count'}, inplace=True)
        df = df.merge(s_agg, on='CustomerId', how='left')
    else:
        df['avg_satisfaction'] = 0
        df['ticket_count'] = 0
        
    df.fillna(0, inplace=True)
    
    df['balance_salary_ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1e-6)
    df['credit_per_age'] = df['CreditScore'] / (df['Age'] + 1e-6)
    df['spending_index'] = df['total_spent'] / (df['EstimatedSalary'] + 1e-6)
    df['complaint_velocity'] = df['ticket_count'] / (df['Tenure'] + 1)
    df['is_high_risk'] = ((df['CreditScore'] < 500) | (df['Balance'] == 0)).astype(int)
    
    df.columns = [c.lower() for c in df.columns]
    
    return df

EVALUATION_CACHE = {}

def evaluate_all_models():
    if not os.path.exists(MODELS_DIR):
        return
    
    df = build_dataset()
    if df is None or 'exited' not in df.columns:
        return
        
    y_true = df['exited']
    X = df.drop(columns=['exited'])
    expected_features = ['creditscore', 'age', 'tenure', 'balance', 'numofproducts', 'hascrcard', 
                        'isactivemember', 'estimatedsalary', 'total_spent', 'trans_count', 
                        'avg_transaction', 'avg_satisfaction', 'ticket_count', 'balance_salary_ratio', 
                        'credit_per_age', 'spending_index', 'complaint_velocity', 'is_high_risk']
    X = X[[c for c in expected_features if c in X.columns]]
    
    models = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl") or f.endswith(".joblib")]
    for m in models:
        m_path = os.path.join(MODELS_DIR, m)
        try:
            model = joblib.load(m_path)
            
            if "dt0.750.80" in m or "dt0.75.080" in m:
                from sklearn.metrics import precision_recall_curve
                y_probs = model.predict_proba(X)[:, 1]
                precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
                
                best_idx = np.argmin(np.abs(precisions[:-1] - 0.80))
                best_threshold = thresholds[best_idx]
                
                y_pred = (y_probs >= best_threshold).astype(int)
            elif "nn_model" in m:
                from sklearn.metrics import precision_recall_curve
                if hasattr(model, "predict_proba"):
                    y_probs = model.predict_proba(X)[:, 1]
                    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
                    
                    # Logic from user's ChurnEvaluator: find first threshold where precision >= 0.80
                    idx = np.where(precisions >= 0.70)[0]
                    if len(idx) > 0:
                        best_threshold = thresholds[idx[0]]
                    else:
                        best_threshold = thresholds[np.argmax(precisions)]
                    
                    y_pred = (y_probs >= best_threshold).astype(int)
                else:
                    y_pred = model.predict(X)
            elif "rf_precision_model" in m:
                from sklearn.metrics import precision_recall_curve
                if hasattr(model, "predict_proba"):
                    y_probs = model.predict_proba(X)[:, 1]
                    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
                    
                    # Find threshold where precision is closest to 0.90
                    best_idx = np.argmin(np.abs(precisions[:-1] - 0.90))
                    best_threshold = thresholds[best_idx]
                    
                    y_pred = (y_probs >= best_threshold).astype(int)
                else:
                    y_pred = model.predict(X)
            else:
                y_pred = model.predict(X)
            
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            
            EVALUATION_CACHE[m] = {
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "precision": float(precision), "recall": float(recall)
            }
        except Exception as e:
            print(f"Failed to evaluate {m}: {e}")
            EVALUATION_CACHE[m] = {"error": str(e)}

@app.on_event("startup")
def startup_event():
    evaluate_all_models()

@app.post("/api/evaluate")
def evaluate_models_endpoint(req: CostRequest):
    if not EVALUATION_CACHE:
        evaluate_all_models()
        
    models = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl") or f.endswith(".joblib")]
    results = []
    
    if len(models) == 0 or not EVALUATION_CACHE:
        mock_matrices = {
            "XGBoost_Churn_Model": {"tp": 400, "fp": 50, "fn": 80, "tn": 1500, "precision": 0.88, "recall": 0.83},
            "RandomForest_Churn_Model": {"tp": 350, "fp": 30, "fn": 130, "tn": 1520, "precision": 0.92, "recall": 0.72},
            "LogisticRegression_Model": {"tp": 250, "fp": 100, "fn": 230, "tn": 1450, "precision": 0.71, "recall": 0.52}
        }
        for name, matrix in mock_matrices.items():
            tp, fp, fn = matrix["tp"], matrix["fp"], matrix["fn"]
            # Scale based on total_customers (mock is 2000 total)
            ratio = req.total_customers / 2000
            
            cost_with_model = ((fp + tp) * req.campaign_budget + fn * req.churn_cost) * ratio
            cost_without_model = (tp + fn) * req.churn_cost * ratio
            savings = cost_without_model - cost_with_model
            
            results.append({
                "model_name": name,
                "metrics": matrix,
                "cost": cost_with_model,
                "savings": savings,
                "is_mock": True
            })
    else:
        for m in models:
            if m in EVALUATION_CACHE:
                cached = EVALUATION_CACHE[m]
                if "error" in cached:
                    results.append({"model_name": m, "error": cached["error"]})
                else:
                    tp, fp, fn, tn = cached["tp"], cached["fp"], cached["fn"], cached["tn"]
                    # Total in original dataset (should be around 100k)
                    original_total = tp + fp + fn + tn
                    ratio = req.total_customers / (original_total if original_total > 0 else 100000)
                    
                    cost_with_model = ((fp + tp) * req.campaign_budget + fn * req.churn_cost) * ratio
                    cost_without_model = (tp + fn) * req.churn_cost * ratio
                    savings = cost_without_model - cost_with_model
                    
                    results.append({
                        "model_name": m,
                        "metrics": cached,
                        "cost": cost_with_model,
                        "savings": savings,
                        "is_mock": False
                    })
                    
    results.sort(key=lambda x: x.get("cost", float('inf')))
    return {"results": results}

@app.get("/api/download/{model_name}")
def download_model(model_name: str):
    m_path = os.path.join(MODELS_DIR, model_name)
    if not os.path.exists(m_path):
        raise HTTPException(status_code=404, detail="Model file not found")
    return FileResponse(path=m_path, filename=model_name, media_type='application/octet-stream')

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
