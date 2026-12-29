"""Rebuild everything:  python run.py   (needs the three Kaggle CSVs in data/raw)"""
import json

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src import evaluate as ev
from src.challenger import Challenger
from src.config import FIGURES, MODELS, RESULTS, SEED
from src.features import build
from src.scorecard import FEATURES, Scorecard

CASE_ID = 137170
SENSITIVE = ["CODE_GENDER", "NAME_FAMILY_STATUS"]

for d in (MODELS, RESULTS, FIGURES):
    d.mkdir(exist_ok=True)

df = build()
train, rest = train_test_split(df, test_size=0.30, stratify=df.TARGET, random_state=SEED)
val, test = train_test_split(rest, test_size=0.50, stratify=rest.TARGET, random_state=SEED)
inputs = [c for c in df if c not in ("SK_ID_CURR", "TARGET")]

card = Scorecard().fit(train, train.TARGET)
xgb_model = Challenger().fit(train[inputs], train.TARGET)
no_sensitive = Challenger().fit(train[[c for c in inputs if c not in SENSITIVE]], train.TARGET)

out = {"data": {"applicants": len(df), "default_rate": df.TARGET.mean(), "train": len(train), "validation": len(val), "test": len(test)}}
out["default_rates"] = ev.population_figures(df)
for name, part in (("validation", val), ("test", test)):
    out[name] = {"scorecard": ev.metrics(part.TARGET, card.predict_pd(part)), "xgboost": ev.metrics(part.TARGET, xgb_model.predict_pd(part)),
                 "xgboost_without_gender_and_marital_status": ev.metrics(part.TARGET, no_sensitive.predict_pd(part))}
s_train, s_val, s_test = (card.score(p) for p in (train, val, test))
out["score"] = {"min": int(s_val.min()), "median": float(s_val.median()), "max": int(s_val.max()), "psi_train_to_test": ev.psi(s_train, s_test)}
band_val, band_test = ev.bands(val.TARGET, s_val), ev.bands(test.TARGET, s_test)
policy, out["two_step_policy_test"] = ev.two_step_policy(test.TARGET, s_test, xgb_model.predict_pd(test))
out["scorecard_coefficients"] = dict(zip(FEATURES, card.lr.coef_[0].round(4)))
out["information_value"] = card.woe.information_value().round(4).to_dict()

shap, base, err = ev.shap_values(xgb_model, val)
out["shap_max_reconstruction_error"] = err
case = val.index[val.SK_ID_CURR == CASE_ID][0]
row = val.loc[[case]]
out["example_applicant"] = {"id": CASE_ID, "xgboost_pd": float(xgb_model.predict_pd(row)[0]), "scorecard_pd": float(card.predict_pd(row)[0]), "score": int(card.score(row).iloc[0]),
                            "defaulted": int(row.TARGET.iloc[0]), "top_effects": shap.loc[case].sort_values(key=np.abs, ascending=False).head(8).round(3).to_dict()}

card.points_table().round(4).to_csv(RESULTS / "scorecard_points.csv", index=False)
band_val.round(4).to_csv(RESULTS / "score_bands_validation.csv"); band_test.round(4).to_csv(RESULTS / "score_bands_test.csv")
policy.to_csv(RESULTS / "two_step_policy_test.csv")
shap.abs().mean().sort_values(ascending=False).round(4).rename("mean_abs_shap").rename_axis("feature").to_csv(RESULTS / "shap_importance.csv")
(RESULTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
joblib.dump(card, MODELS / "scorecard.joblib"); joblib.dump(xgb_model, MODELS / "xgboost.joblib")
ev.figures(card, val, card.predict_pd(val), xgb_model.predict_pd(val), s_val.to_numpy(), band_val, shap, base[0], case)
print(json.dumps(out, indent=1, default=float)); print(band_val.round(4), band_test.round(4), policy, sep="\n\n")
