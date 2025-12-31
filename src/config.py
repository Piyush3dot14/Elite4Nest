BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.1"
MAX_SEQ_LEN = 512
BATCH_SIZE = 8
RANDOM_STATE = 42

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss"
}
