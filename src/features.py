"""Build one row per applicant from the three raw Home Credit tables."""
import numpy as np
import pandas as pd

from src.config import PROCESSED, RAW


def application_features(app):
    df = app.copy()
    # 365243 is a code for "not employed" (mostly pensioners), not a duration
    df["IS_UNEMPLOYED"] = (df.DAYS_EMPLOYED == 365243).astype("int8")
    df["DAYS_EMPLOYED"] = df.DAYS_EMPLOYED.where(df.DAYS_EMPLOYED != 365243)
    new = pd.DataFrame(index=df.index)
    new["age_years"] = -df.DAYS_BIRTH / 365.25
    new["employment_years"] = (-df.DAYS_EMPLOYED).clip(lower=0) / 365.25
    new["employment_to_age_ratio"] = (new.employment_years / new.age_years).clip(0, 1)
    income = df.AMT_INCOME_TOTAL.replace(0, np.nan)
    new["annuity_income_ratio"] = df.AMT_ANNUITY / income
    new["credit_income_ratio"] = df.AMT_CREDIT / income
    new["income_per_family_member"] = df.AMT_INCOME_TOTAL / df.CNT_FAM_MEMBERS.replace(0, np.nan)
    new["credit_to_goods_ratio"] = (df.AMT_CREDIT / df.AMT_GOODS_PRICE.replace(0, np.nan)).clip(0, 5)
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    for i in (1, 2, 3):
        new[f"ext_source_{i}_missing"] = ext[f"EXT_SOURCE_{i}"].isna().astype("int8")
    new["ext_source_count_available"] = ext.notna().sum(axis=1)
    new["external_score_mean"] = ext.mean(axis=1)
    new["external_score_std"] = ext.std(axis=1)
    enquiries = [c for c in df if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    new["enquiry_count_total"] = df[enquiries].sum(axis=1)
    new["enquiry_count_year"] = df.AMT_REQ_CREDIT_BUREAU_YEAR
    new["document_count_provided"] = df[[c for c in df if c.startswith("FLAG_DOCUMENT_")]].sum(axis=1)
    return pd.concat([df, new], axis=1)


def bureau_features(b):
    b = b.assign(active=b.CREDIT_ACTIVE.eq("Active"), closed=b.CREDIT_ACTIVE.eq("Closed"),
                 late=b.CREDIT_DAY_OVERDUE.gt(0), days_late=b.CREDIT_DAY_OVERDUE.where(b.CREDIT_DAY_OVERDUE > 0))
    g = b.groupby("SK_ID_CURR")
    out = g.agg(
        bureau_record_count=("SK_ID_BUREAU", "count"), bureau_active_count=("active", "sum"),
        bureau_closed_count=("closed", "sum"), bureau_overdue_count=("late", "sum"),
        bureau_max_days_overdue=("CREDIT_DAY_OVERDUE", "max"), bureau_avg_days_overdue_when_late=("days_late", "mean"),
        bureau_total_credit_sum=("AMT_CREDIT_SUM", "sum"), bureau_average_credit=("AMT_CREDIT_SUM", "mean"),
        bureau_max_credit=("AMT_CREDIT_SUM", "max"), bureau_total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_max_credit_overdue=("AMT_CREDIT_MAX_OVERDUE", "max"), bureau_total_prolonged=("CNT_CREDIT_PROLONG", "sum"),
        bureau_avg_prolonged=("CNT_CREDIT_PROLONG", "mean"), bureau_credit_types_count=("CREDIT_TYPE", "nunique"),
        bureau_days_since_last_update=("DAYS_CREDIT_UPDATE", "max"), bureau_days_since_last_credit=("DAYS_CREDIT", "max"))
    out["bureau_avg_days_overdue_when_late"] = out.bureau_avg_days_overdue_when_late.fillna(0)
    out["bureau_active_ratio"] = out.bureau_active_count / out.bureau_record_count
    out["bureau_overdue_ratio"] = out.bureau_overdue_count / out.bureau_record_count
    out["bureau_debt_to_credit_ratio"] = (out.bureau_total_debt / out.bureau_total_credit_sum.replace(0, np.nan)).clip(0, 1)
    return out


def previous_features(p):
    s = p.NAME_CONTRACT_STATUS
    p = p.assign(ok=s.eq("Approved"), refused=s.eq("Refused"), canceled=s.eq("Canceled"),
                 unused=s.eq("Unused offer"), repeat=p.NAME_CLIENT_TYPE.eq("Repeater"))
    out = p.groupby("SK_ID_CURR").agg(
        prev_application_count=("SK_ID_PREV", "count"), prev_approved_count=("ok", "sum"),
        prev_refused_count=("refused", "sum"), prev_canceled_count=("canceled", "sum"),
        prev_unused_count=("unused", "sum"), prev_repeater_flag=("repeat", "max"),
        prev_avg_credit=("AMT_CREDIT", "mean"), prev_total_credit=("AMT_CREDIT", "sum"),
        prev_max_credit=("AMT_CREDIT", "max"), prev_avg_annuity=("AMT_ANNUITY", "mean"),
        prev_avg_application_amt=("AMT_APPLICATION", "mean"), prev_avg_down_payment_rate=("RATE_DOWN_PAYMENT", "mean"),
        prev_days_since_last_decision=("DAYS_DECISION", "max"), prev_avg_instalments=("CNT_PAYMENT", "mean"),
        prev_max_instalments=("CNT_PAYMENT", "max"))
    out["prev_repeater_flag"] = out.prev_repeater_flag.astype("int8")
    out["prev_approval_rate"] = out.prev_approved_count / out.prev_application_count
    out["prev_refusal_rate"] = out.prev_refused_count / out.prev_application_count
    return out


def build():
    app = application_features(pd.read_csv(RAW / "application_train.csv"))
    bureau_cols = ["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                   "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "CREDIT_TYPE", "DAYS_CREDIT_UPDATE", "DAYS_CREDIT"]
    prev_cols = ["SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "NAME_CLIENT_TYPE", "AMT_CREDIT", "AMT_ANNUITY",
                 "AMT_APPLICATION", "RATE_DOWN_PAYMENT", "DAYS_DECISION", "CNT_PAYMENT"]
    # Left joins keep applicants who have no credit history
    df = app.join(bureau_features(pd.read_csv(RAW / "bureau.csv", usecols=bureau_cols)), on="SK_ID_CURR")
    df = df.join(previous_features(pd.read_csv(RAW / "previous_application.csv", usecols=prev_cols)), on="SK_ID_CURR")
    assert len(df) == 307_511 and df.SK_ID_CURR.is_unique
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"features: {df.shape[0]:,} applicants, {df.shape[1] - 2} features")
    return df


if __name__ == "__main__":
    build()
