import xgboost as xgb
from src.config import XGB_PARAMS

def train_xgb(X, y):
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X, y)
    return model
