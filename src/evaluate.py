"""Metrics, tables and figures. Everything quoted in the README comes from here."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from src.config import FIGURES

GREEN, RED, GOLD, INK, GREY = "#2d6a4f", "#a14e3b", "#c8892b", "#22301f", "#8d8f86"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})
BANDS = [0, 520, 540, 560, 580, 600, 1000]
BAND_NAMES = ["Below 520", "520 to 539", "540 to 559", "560 to 579", "580 to 599", "600 and above"]
THRESHOLD = 0.15


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIGURES / f"{name}.png", dpi=150); plt.close(fig)


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    flagged = p >= THRESHOLD
    return {"roc_auc": auc, "gini": 2 * auc - 1, "ks": (tpr - fpr).max(), "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "mean_predicted_pd": p.mean(), "flagged": int(flagged.sum()),
            "defaults_caught": int((flagged & (y == 1)).sum()), "good_loans_flagged": int((flagged & (y == 0)).sum())}


def psi(a, b, bins=10):
    """Population stability index: has the score distribution shifted?"""
    e = np.quantile(a, np.linspace(0, 1, bins + 1)); e[0], e[-1] = -np.inf, np.inf
    x, z = (np.histogram(v, e)[0] / len(v) for v in (a, b))
    return float(((x - z) * np.log(x / z)).sum())


def bands(y, score):
    g = pd.DataFrame({"band": pd.cut(score, BANDS, right=False, labels=BAND_NAMES), "y": y.to_numpy()}).groupby("band", observed=False).y
    return pd.DataFrame({"applicants": g.size(), "share": g.size() / len(y), "default_rate": g.mean()})


def two_step_policy(y, score, pd_xgb):
    """Scorecard decides the clear cases, XGBoost the middle. Compare at the SAME approval rate."""
    y, score = y.to_numpy(), np.asarray(score)
    middle = (score >= 510) & (score < 570)
    approve = (score >= 570) | (middle & (pd_xgb < 0.08))
    n = approve.sum()
    def same_n(risk):
        keep = np.zeros(len(y), bool); keep[np.argsort(risk, kind="stable")[:n]] = True; return keep
    rows = {"Two-step": approve, "Scorecard only": same_n(-score), "XGBoost only": same_n(pd_xgb)}
    out = pd.DataFrame({k: {"approved": int(v.sum()), "defaults_approved": int(y[v].sum()), "default_rate": y[v].mean()} for k, v in rows.items()}).T
    return out, {"share_sent_to_xgboost": float(middle.mean()), "share_auto_approved": float((score >= 570).mean()),
                 "share_auto_declined": float((score < 510).mean()), "approval_rate": float(approve.mean())}


def shap_values(challenger, df):
    """Exact TreeSHAP contributions in log-odds, computed by XGBoost itself."""
    x = challenger.prepare(df)
    c = challenger.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    margin = challenger.model.predict(x, output_margin=True)
    return pd.DataFrame(c[:, :-1], columns=x.columns, index=df.index), c[:, -1], float(np.abs(c.sum(1) - margin).max())


def figures(card, val, sc, xg, score_val, band_val, shap, base, case):
    y = val.TARGET
    iv = card.woe.information_value()[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6)); ax.barh(iv.index, iv, color=[GREEN if v > .1 else GREY for v in iv])
    for i, v in enumerate(iv): ax.text(v + .006, i, f"{v:.3f}", va="center", fontsize=9.5)
    ax.set(title="Information value of the eight scorecard inputs", xlabel="Information value (training data)", xlim=(0, .65)); save(fig, "information_value")

    for col, label in (("external_score_mean", "External credit score"), ("bureau_debt_to_credit_ratio", "Debt-to-credit ratio across lenders")):
        t = card.woe.tables[col]; order = [b for b in t.index if b != "Missing"]
        order = sorted(order, key=lambda b: float(b.split(",")[0].strip("[").replace("-inf", "-9"))) + ["Missing"]; t = t.loc[order]
        names = [b.replace("[-inf, ", "below ").rstrip(")") if "-inf" in b else b.replace("[", "").replace(", inf)", " and above").rstrip(")").replace(", ", " to ") for b in order]
        fig, ax = plt.subplots(figsize=(9, 4.4)); ax.bar(names, t.default_rate * 100, color=[GREY if b == "Missing" else GREEN if w > 0 else RED for b, w in zip(order, t.woe)], width=.62)
        for i, (r, w) in enumerate(zip(t.default_rate * 100, t.woe)): ax.text(i, r + .25, f"{r:.1f}%\nWOE {w:+.2f}", ha="center", fontsize=9)
        ax.set(title=f"{label}: default rate and Weight of Evidence", ylabel="Default rate, %", ylim=(0, t.default_rate.max() * 122)); save(fig, f"woe_{col}")

    fig, ax = plt.subplots(figsize=(9, 4.4)); b = np.arange(500, 655, 5)
    ax.hist(score_val[(y == 0).to_numpy()], b, density=True, color=GREEN, alpha=.6, label="Repaid"); ax.hist(score_val[(y == 1).to_numpy()], b, density=True, color=RED, alpha=.55, label="Defaulted")
    ax.set(title="Scores of borrowers who repaid and who defaulted", xlabel="Score (higher = safer)", ylabel="Share of each group"); ax.set_yticks([]); ax.legend(); save(fig, "score_distribution")

    fig, ax = plt.subplots(figsize=(9, 4.4)); r = band_val.default_rate * 100; ax.bar(r.index, r, color=GREEN, width=.6)
    for i, (v, n) in enumerate(zip(r, band_val.applicants)): ax.text(i, v + .35, f"{v:.1f}%", ha="center", fontweight="bold"); ax.text(i, -1.0, "", ha="center")
    ax.set(title="Default rate by score band", ylabel="Default rate, %", ylim=(0, r.max() * 1.15)); save(fig, "default_rate_by_band")

    q = pd.qcut(sc, 10, labels=False, duplicates="drop"); g = pd.DataFrame({"q": q, "p": sc, "y": y.to_numpy()}).groupby("q").mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.4)); i = np.arange(len(g)); ax.bar(i - .2, g.p, .38, color=GREY, label="Predicted"); ax.bar(i + .2, g.y, .38, color=GREEN, label="Observed")
    ax.set_xticks(i, [f"{k + 1}" for k in i]); ax.set(title="Scorecard calibration by risk decile", xlabel="Decile of predicted risk (1 = safest)", ylabel="Default rate, %"); ax.legend(); save(fig, "calibration")

    fig, ax = plt.subplots(figsize=(6.2, 5)); 
    for p, n, c in ((xg, "XGBoost", GOLD), (sc, "Scorecard", GREEN)):
        f, t, _ = roc_curve(y, p); ax.plot(f, t, color=c, lw=2, label=f"{n} ({roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ":", color=GREY); ax.set(title="ROC curves, validation set", xlabel="Good loans flagged", ylabel="Defaults caught"); ax.legend(loc="lower right"); save(fig, "roc")
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for p, n, c in ((xg, "XGBoost", GOLD), (sc, "Scorecard", GREEN)):
        pr, rc, _ = precision_recall_curve(y, p); ax.plot(rc[:-30], pr[:-30], color=c, lw=2, label=f"{n} ({average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), ls=":", color=GREY); ax.set(title="Precision and recall, validation set", xlabel="Recall", ylabel="Precision", ylim=(0, 1)); ax.legend(); save(fig, "precision_recall")

    ts = np.arange(.08, .31, .02); fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for p, n, c in ((xg, "XGBoost", GOLD), (sc, "Scorecard", GREEN)):
        ax[0].plot(ts, [100 * ((p >= t) & (y == 1)).sum() / y.sum() for t in ts], color=c, lw=2, marker="o", ms=4, label=n)
        ax[1].plot(ts, [100 * y[p >= t].mean() for t in ts], color=c, lw=2, marker="o", ms=4, label=n)
    for a, t in zip(ax, ("Share of defaults caught, %", "Flagged loans that did default, %")): a.axvline(THRESHOLD, ls=":", color=GREY); a.set(title=t, xlabel="Flag when predicted PD is at least"); a.set_ylim(0)
    ax[0].legend(); save(fig, "threshold_tradeoffs")

    imp = shap.abs().mean().sort_values(ascending=False).head(12)[::-1]; fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(imp.index, imp, color=[RED if c == "CODE_GENDER" else GREEN for c in imp.index]); ax.set(title="What drives the XGBoost model (gender in red)", xlabel="Average size of effect on log-odds"); save(fig, "shap_global")

    s = shap.loc[case].sort_values(key=np.abs, ascending=False); top = s.head(9); rest = s.iloc[9:].sum()
    items = list(top.items()) + [("164 other features", rest)]; left = base; fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, (n, v) in enumerate(items[::-1]):
        ax.barh(i, v, left=left, color=RED if v > 0 else GREEN, height=.62); ax.text(max(left, left + v) + .02, i, f"{v:+.2f}", va="center", fontsize=9.5); left += v
    raw = val.loc[case]; f = lambda n: n if n not in raw.index else f"{n} = {raw[n]:.3g}" if isinstance(raw[n], (float, np.floating)) and raw[n] < 1000 else f"{n} = {raw[n]}"
    ax.set_yticks(range(len(items)), [f(n) for n, _ in items[::-1]], fontsize=9.5); ax.axvline(base, ls=":", color=GREY); ax.axvline(left, ls=":", color=INK)
    ax.set(title=f"One applicant: from average risk to {1 / (1 + np.exp(-left)):.1%}", xlabel="Log-odds of default (red raises risk, green lowers it)"); ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + .12); save(fig, "shap_one_applicant")


def population_figures(df):
    y = df.TARGET * 100
    ages = pd.cut(df.age_years, [0, 25, 35, 45, 55, 65, 100], right=False, labels=["Under 25", "25 to 34", "35 to 44", "45 to 54", "55 to 64", "65 and over"])
    edu = df.NAME_EDUCATION_TYPE.replace({"Secondary / secondary special": "Secondary", "Incomplete higher": "Some higher"})
    edu = edu.where(edu != "Academic degree", "Higher education")
    order = ["Lower secondary", "Secondary", "Some higher", "Higher education"]
    out = {}
    for name, g, idx, title in (("age", ages, ages.cat.categories, "Default rate by age"), ("education", edu, order, "Default rate by education")):
        r = y.groupby(g, observed=False).mean().loc[idx]; out[name] = r.round(2).to_dict()
        fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(list(r.index), r, color=GREEN, width=.6)
        for i, v in enumerate(r): ax.text(i, v + .2, f"{v:.1f}%", ha="center", fontweight="bold")
        ax.axhline(y.mean(), ls=":", color=GREY); ax.set(title=title + " (dotted line = average)", ylabel="Default rate, %", ylim=(0, r.max() * 1.15)); save(fig, f"default_rate_by_{name}")
    has = df.bureau_record_count.notna()
    out["credit_bureau_history"] = {"on file": round(y[has].mean(), 2), "none": round(y[~has].mean(), 2)}
    return out
