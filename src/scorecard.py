"""Weight of Evidence (WOE) scorecard: bin, encode, fit, convert to points."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import SEED

FEATURES = ["external_score_mean", "employment_years", "bureau_debt_to_credit_ratio", "age_years",
            "prev_refusal_rate", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "AMT_CREDIT"]
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20          # 600 points = 50 good loans per bad one; +20 points doubles that
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
MISSING = "Missing"


class WoeEncoder:
    """Quintile bins for numbers, one bin per category for text. Learned from training rows only."""

    def __init__(self, n_bins=5, smoothing=0.5, rare=0.01):
        self.n_bins, self.smoothing, self.rare = n_bins, smoothing, rare
        self.edges, self.common, self.tables = {}, {}, {}

    def _labels(self, x):
        if x.name in self.edges:
            cut = pd.cut(x, [-np.inf, *self.edges[x.name], np.inf], right=False)
            return cut.astype(object).where(x.notna(), MISSING).astype(str)
        text = x.astype(object).where(x.notna(), MISSING).astype(str)
        return text.where(text.isin(self.common[x.name]), "Rare categories")

    def fit(self, df, y):
        goods, bads = (y == 0).sum(), (y == 1).sum()
        for col in df:
            x = df[col]
            if pd.api.types.is_numeric_dtype(x):
                q = np.unique(x.quantile(np.linspace(0, 1, self.n_bins + 1)).to_numpy())
                self.edges[col] = q[1:-1]
            else:
                share = x.astype(object).where(x.notna(), MISSING).astype(str).value_counts(normalize=True)
                self.common[col] = set(share[share >= self.rare].index)
            t = pd.crosstab(self._labels(x), y).rename(columns={0: "goods", 1: "bads"})
            t["share_good"] = (t.goods + self.smoothing) / (goods + self.smoothing * len(t))
            t["share_bad"] = (t.bads + self.smoothing) / (bads + self.smoothing * len(t))
            t["woe"] = np.log(t.share_good / t.share_bad)          # above 0 = safer than average
            t["default_rate"] = t.bads / (t.goods + t.bads)
            t["iv"] = (t.share_good - t.share_bad) * t.woe
            self.tables[col] = t.drop(columns=["share_good", "share_bad"])
        return self

    def transform(self, df):
        return pd.DataFrame({c: self._labels(df[c]).map(self.tables[c].woe).fillna(0).astype(float) for c in self.tables},
                            index=df.index)

    def information_value(self):
        return pd.Series({c: t.iv.sum() for c, t in self.tables.items()}).sort_values(ascending=False)


class Scorecard:
    def fit(self, df, y):
        self.woe = WoeEncoder().fit(df[FEATURES], y)
        self.lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(self.woe.transform(df[FEATURES]), y)
        base = (OFFSET - FACTOR * self.lr.intercept_[0]) / len(FEATURES)
        self.points = {c: (base - FACTOR * b * self.woe.tables[c].woe).round().astype(int)
                       for c, b in zip(FEATURES, self.lr.coef_[0])}
        return self

    def predict_pd(self, df):
        return self.lr.predict_proba(self.woe.transform(df[FEATURES]))[:, 1]

    def score(self, df):
        """Add up the whole-number points for each applicant."""
        return sum(self.woe._labels(df[c]).map(p).fillna(round(p.mean())) for c, p in self.points.items()).astype(int)

    def points_table(self):
        rows = [self.woe.tables[c][["goods", "bads", "default_rate", "woe"]].assign(feature=c, points=self.points[c])
                for c in FEATURES]
        return pd.concat(rows).rename_axis("bin").reset_index()[["feature", "bin", "goods", "bads", "default_rate", "woe", "points"]]


def score_to_pd(score):
    return 1 / (1 + np.exp((np.asarray(score) - OFFSET) / FACTOR))
