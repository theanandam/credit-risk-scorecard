"""XGBoost challenger on all 173 features."""
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from src.config import SEED


class Challenger:
    def fit(self, df, y):
        self.columns = list(df.columns)
        self.text = [c for c in df if not np.issubdtype(np.dtype(df[c].dtype) if df[c].dtype.kind in "iufb" else object, np.number)
                     and df[c].dtype.kind != "b"]
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
        self.encoder.fit(df[self.text].astype(object))
        self.model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                   tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=2)
        self.model.fit(self.prepare(df), y)
        return self

    def prepare(self, df):
        x = df[self.columns].copy()
        x[self.text] = self.encoder.transform(x[self.text].astype(object))
        return x.astype("float64")

    def predict_pd(self, df):
        return self.model.predict_proba(self.prepare(df))[:, 1]
