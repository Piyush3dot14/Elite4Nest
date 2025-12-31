import numpy as np

def ensemble_predict(models, X):
    preds = [m.predict_proba(X)[:, 1] for m in models]
    return np.mean(preds, axis=0)
