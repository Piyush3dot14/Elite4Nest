from imblearn.ensemble import BalancedBaggingClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb

def train_smote_bagging(X, y):
    base = xgb.XGBClassifier()
    model = BalancedBaggingClassifier(
        estimator=base,
        sampling_strategy="auto",
        replacement=False,
        random_state=42
    )
    model.fit(X, y)
    return model
