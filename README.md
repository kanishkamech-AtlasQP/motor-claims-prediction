# Predicting Motor Insurance Claims at the Point of Underwriting

**Kanishka Singh** · UC Berkeley Professional Certificate in Machine Learning & AI · Capstone Part 1 (Module 20)

## Executive summary
Using only information known when a motor policy is sold, a baseline logistic regression already ranks policies by claim risk clearly better than chance (**ROC-AUC 0.64**).
Reviewing the riskiest 20% of policies would catch **35% of all claimants**, 1.75× better than random review.
The strongest risk drivers are the **no-claims (bonus-malus) rating**, **young drivers** and **urban location**.
Claim *size*, by contrast, is barely predictable from the same information: most claims cost about €1,170, and a rare tail of very large claims drives cost.

## Rationale
An insurer prices policies and plans claims staffing before it knows who will claim. If risk is misjudged, safe drivers subsidise risky ones, underwriters spend time on low-risk cases, and claims teams are caught short.
Better day-one risk estimates support fairer pricing, targeted underwriting referral and claims capacity planning.

## Research question
Using only information available when a motor insurance policy is sold, can we predict (a) **which policyholders will make a claim** and (b) **how expensive that claim is likely to be**?

## Data sources
Two linked public tables from the French Motor Third-Party Liability portfolio (freMTPL2), joined on the policy ID:
- `freMTPL2freq.zip`: 678,013 policies with driver age, vehicle age, power, brand and fuel, bonus-malus rating, area, region, population density, time on cover and claim count ([OpenML 41214](https://www.openml.org/d/41214)). Zipped to fit GitHub's upload limit.
- `freMTPL2sev.csv`: 26,639 individual claim amounts ([OpenML 41215](https://www.openml.org/d/41215)).

## Methodology
1. **Data cleaning:** the data has no missing values or duplicate policies. I capped exposure above 1 year (1,224 records) and claim counts above 4, and winsorised extreme vehicle age, driver age and bonus-malus values. I dropped 195 claims with no matching policy, and kept 9,116 claimant policies with no recorded amount for the frequency model only.
2. **Outlier analysis:** box plots and the IQR rule. Density outliers are genuine (cities), so density is log-transformed rather than removed. Claim amounts are extremely skewed: the median is €1,172, the maximum €4.08M, and the top 1% of claims make up 38% of total cost.
3. **Feature engineering:** claim flag and claims-per-year targets, average and log severity, log density and log exposure, age, vehicle-age and bonus-malus bands, and young-driver, malus and large-claim flags.
4. **EDA:** exposure-weighted claim frequency by rating factor and region, correlation analysis, and severity by segment.
5. **Baseline models:** logistic regression (class-balanced) for claim / no claim, and linear regression on log claim size. Both are compared with naive dummy models, using a stratified 80/20 split and 5-fold cross-validation.

## Results
**What the data shows**

![Claim frequency by rating factor](fig_04_claim_frequency_by_factor.png)

- Only **5% of policies claim**, so accuracy is misleading: a model that always predicts "no claim" scores 95% and is useless.
- **Bonus-malus:** drivers in malus (rating above 100) claim about 0.38 times per policy-year, versus 0.08 at the maximum discount (**~4.7×**).
- **Young drivers (18–21):** 0.23 claims per policy-year, more than **twice** the portfolio average of 0.10.
- **Urban areas:** frequency rises steadily from area A (0.08) to F (0.14). New vehicles (0–1 years) are also riskier.
- **Claim size hardly varies by segment.** The median claim is €1,172 in every area, which points to standard settlement amounts for minor claims.

**Baseline model performance (test set, 135,603 policies)**

| Model | ROC-AUC | PR-AUC | Claimants caught in top 20% |
|---|---|---|---|
| Dummy (always "no claim") | 0.500 | 0.050 | 20% |
| **Logistic regression** | **0.639** | **0.090** | **35%** |

5-fold cross-validated ROC-AUC: **0.635 ± 0.004** (stable).

![ROC and cumulative gains](fig_08_baseline_roc_gains.png)

**Evaluation metric: ROC-AUC.** The business use is ranking applications by risk, for pricing and for referral to senior underwriters. ROC-AUC measures exactly that ranking quality and isn't distorted by the 5% claim rate.
A value of 0.64 means a random claimant is ranked above a random non-claimant 64% of the time (50% = chance), which is typical for policy-level motor data.

**Claim severity baseline:** linear regression on log claim size explains under 2% of the variance (R² 0.017), and its MAE (about €1,350 per claim) doesn't beat simply predicting the median claim (about €1,280).
Claim size is essentially unpredictable from underwriting data, which is itself a useful operational finding.

## Next steps (Module 24)
- Compare the baseline with decision trees, KNN, and **random forest and gradient boosting ensembles**, tuned with GridSearchCV.
- Tune the decision threshold to a realistic underwriting referral capacity (for example, the top 10–20% of applications).
- Reframe severity as a **large-claim classifier** (above the 95th percentile, €4,862) to support claims triage.
- Produce a non-technical report with recommendations for pricing, underwriting referral and claims capacity.

## Outline of project
- [capstone_eda_baseline.ipynb](capstone_eda_baseline.ipynb): data cleaning, outlier analysis, feature engineering, EDA and baseline models
- `fig_*.png`: key figures used in this README
- `freMTPL2freq.zip`, `freMTPL2sev.csv`: the data

## Contact and further information
Kanishka Singh, via GitHub.
