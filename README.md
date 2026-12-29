# Two Ways to Underwrite a Loan

A points-based credit scorecard and an XGBoost model, built on 307,511 loan applications and compared fairly.

Scorecards are easy to explain. Machine learning ranks risk better. This project measures how much better, and what a lender gives up to get it.

![Default rate by score band](figures/default_rate_by_band.png)

## Results on 46,127 applications neither model had seen

| | Scorecard (8 inputs) | XGBoost (173 inputs) | XGBoost without gender and marital status |
|---|---|---|---|
| ROC-AUC | 0.729 | **0.776** | 0.772 |
| Gini | 0.458 | **0.552** | 0.544 |
| KS | 0.349 | **0.418** | 0.411 |
| Average precision | 0.197 | **0.267** | 0.261 |
| Defaults caught at a 15% cut-off | 1,486 | **1,698** | 1,685 |
| Good loans wrongly flagged | 5,671 | 5,000 | **4,974** |

1. **The scorecard separates risk well.** On the validation set, borrowers scoring below 520 defaulted 31.6% of the time, against 1.6% for those at 600 or above: a 20-fold gap.
2. **XGBoost is clearly better.** It catches 14% more defaults while flagging 12% fewer good loans.
3. **The scorecard keeps 83% of XGBoost's Gini with 8 inputs instead of 173.**
4. **Gender was the second strongest driver of the XGBoost model.** Lending on it is unlawful in many places, including the US. Removing gender and marital status cost only 0.004 of AUC, so there is no good reason to keep them.

## Using both together

The scorecard handles clear cases and XGBoost decides the middle (scores of 510 to 569). All three policies below approve the same 31,899 applications:

| Policy | Defaults approved | Default rate |
|---|---|---|
| Scorecard only | 1,398 | 4.4% |
| Two-step | 1,190 | 3.7% |
| XGBoost only | 1,156 | 3.6% |

The two-step policy avoids 15% of the scorecard's bad approvals, and 48% of applicants are approved on the scorecard alone. XGBoost alone is slightly better still. The case for two steps is explanation, not accuracy.

## How it works

1. **Features.** 1.7 million credit bureau records and 1.7 million past applications are rolled up to one row per applicant. Left joins keep people with no credit history.
2. **Split.** 70% train, 15% validation, 15% test, stratified by outcome. Bins, encoders and models are learned from training rows only.
3. **Scorecard.** Each input is cut into bins, converted to Weight of Evidence, fitted with logistic regression and turned into whole-number points. 600 points means 50 good loans for every bad one, and every 20 points doubles those odds. The full table is in [`results/scorecard_points.csv`](results/scorecard_points.csv).
4. **Challenger.** XGBoost with 300 trees of depth 5.
5. **Explanations.** TreeSHAP breaks every XGBoost prediction into the effect of each input.

![One applicant explained](figures/shap_one_applicant.png)

This applicant was rated a 23.9% risk, mostly because of a weak external credit score. They repaid. A high predicted risk is not a verdict on one person.

## Limits

- **Age has the wrong sign.** Older applicants default less, yet the scorecard gives them one point fewer because employment and external scores already carry that effect. It adds almost nothing and should be dropped.
- **Loan size is not monotonic.** Mid-sized loans are riskiest, so its points rise and fall.
- **One input does most of the work.** The external credit score has an information value of 0.57; the next is 0.11.
- **The split is random, not by time**, because the data has no application dates. Real performance after deployment could be lower.
- **Only approved loans have outcomes.** Applicants the lender rejected are missing, so results may not hold for them.
- **No fairness audit.** Removing gender does not remove other inputs that stand in for it.
- The 15% cut-off and the 8% rule in the two-step policy were chosen for illustration, not from profit data.

## Run it

1. Join the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition on Kaggle and download the data. Its rules do not allow sharing the files, so they are not here.
2. Put `application_train.csv`, `bureau.csv` and `previous_application.csv` in `data/raw/`.
3. Run:

```bash
pip install -r requirements.txt
python run.py
```

It takes a few minutes and about 2 GB of memory, and rebuilds everything in `results/` and `figures/`. XGBoost results can differ in the third decimal between versions.

## Files

```
run.py               Runs every step
src/features.py      Raw tables to 173 features
src/scorecard.py     WOE bins, logistic regression, points
src/challenger.py    XGBoost
src/evaluate.py      Metrics, SHAP and charts
results/             Every number quoted above
figures/             Charts
```

## Author

Anand Vardhan Shukla
