# Predicting Motor Insurance Claims at the Point of Underwriting

**Kanishka Singh** · UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence · Capstone Project

**Jupyter notebooks:**
1. [capstone_eda_baseline.ipynb](capstone_eda_baseline.ipynb): data cleaning, exploratory analysis and a baseline model
2. [capstone_model_comparison.ipynb](capstone_model_comparison.ipynb): statistical tests, comparison of seven models, the final model and business findings

---

## Executive summary

**The question:** when an insurer sells a car insurance policy, can it tell, using only what it knows on day one, which customers are likely to make a claim, and how expensive those claims will be?

**The answer:** partly. *Whether* a customer claims can be predicted usefully. *How much* a claim will cost cannot.

- Using 678,013 real French motor policies, the best model (**gradient boosting**) ranks customers by claim risk far better than chance.
- **If underwriters reviewed only the 20% of new applications that the model rates riskiest, they would see 45% of all future claimants, more than twice what random checking would find.** Reviewing just the riskiest 10% would find 30% of claimants, three times better than random.
- The most important warning signs are **a poor no-claims record** (drivers with a penalty rating claim several times more often), **a brand-new vehicle**, the **vehicle brand**, and **driver age**.
- **Claim size could not be predicted** from policy information. Most claims cost about €1,170, but a rare few cost hundreds of thousands. What drives cost is what happens in the accident, which is only known after the claim arrives.

**What this means for an insurer:** use day-one data to price fairly and to focus expert underwriting where it matters, and plan claims handling around a steady flow of standard-sized claims, with large claims identified at the point of claim, not at sale.

---

## Rationale: why this matters

An insurer must set a price and decide how much scrutiny each application gets *before* it knows who will claim. Getting this wrong is costly:

- **Unfair pricing:** safe drivers end up subsidising risky ones, and good customers leave for cheaper competitors.
- **Wasted expert time:** experienced underwriters spend time on low-risk applications while risky ones slip through.
- **Claims teams caught short:** without knowing what's coming, claims capacity is hard to plan.

Having led insurance operations teams for many years, I see slow turnaround and high volumes of small claims as everyday challenges. This project tests how far data available on day one can help with both.

## Research question

Using only information available when a motor insurance policy is sold, can we predict:
1. **which policyholders will make a claim** during the policy period, and
2. **how expensive their claims are likely to be?**

## Data sources

Two linked public datasets from a French motor insurance portfolio (freMTPL2), joined using the policy number:

| Dataset | What it contains | Size |
|---|---|---|
| [freMTPL2freq](https://www.openml.org/d/41214) | One row per policy: driver age, vehicle age, power, brand and fuel, no-claims (bonus-malus) rating, area, region, population density, time on cover, number of claims | 678,013 policies |
| [freMTPL2sev](https://www.openml.org/d/41215) | One row per claim: the amount paid | 26,639 claims |

Only **5% of policies made a claim**. Claim amounts are extremely uneven: the median claim is €1,172 and 80% are under €1,500, but the largest is over €4 million, and the top 1% of claims make up 38% of total cost.

## Methodology

1. **Cleaning:** the data had no missing values or duplicate policies. I corrected recording errors (1,224 policies on cover for more than a year), capped a handful of implausible values (up to 16 claims on one policy, vehicles aged 100), and set aside 195 claims that couldn't be matched to a policy.
2. **Exploration:** charts of claim rates by each customer and vehicle characteristic, backed by **statistical tests** to confirm the patterns are real rather than chance.
3. **Feature engineering:** new variables such as age bands, a young-driver flag, a penalty-rating flag, and log transformations to handle extreme values.
4. **Modelling:** seven different prediction methods were compared:
   - logistic regression (the starting baseline)
   - decision tree
   - k-nearest neighbours
   - support vector machine
   - neural network
   - random forest
   - gradient boosting

   Each was **fine-tuned automatically (grid search)** and checked on several different slices of the data (**cross-validation**). All were then scored on 135,603 policies they had never seen.
5. **Interpretation:** which factors drive risk, and how a model could be used in a real underwriting workflow.

### How the models were scored, in plain terms

Because only 5% of customers claim, a "model" that simply predicts *no one will claim* is 95% accurate, and completely useless. So accuracy is the wrong yardstick.

Instead I used **ROC-AUC**, which answers one simple question: *if you pick one customer who claimed and one who didn't, how often does the model rate the claimant as riskier?*
- **0.5** means a coin toss.
- **1.0** means perfect ranking.

In motor insurance, most individual claims are down to chance, so scores around **0.7 are considered good**.

I also report what matters operationally: **what share of claimants a referral team would catch** if it reviewed only the riskiest 10%, 20% or 30% of applications.

## Results

### 1. Clear risk patterns exist, and they are statistically real

![Claim frequency by rating factor](fig_04_claim_frequency_by_factor.png)

| Pattern | Evidence |
|---|---|
| A poor no-claims record is the strongest single warning sign | Drivers on a penalty rating claim about **0.38 times per year**, against **0.08** for those on the best rating (about 4.7×) |
| Young drivers claim more often | 18–21-year-olds claim at **more than twice** the average rate. Across all drivers aged 18–25, 6.7% claimed against 4.9% of older drivers, with no overlap in the 95% confidence ranges |
| Urban areas claim more | Claim frequency rises steadily from the most rural areas (0.08 per year) to the most urban (0.14) |
| Claim size barely varies | The median claim is **exactly €1,172 in every area**; no statistically significant difference by area |

### 2. Gradient boosting is the best model

![Model comparison](fig_10_model_comparison.png)

| Model | Score (ROC-AUC on unseen policies) |
|---|---|
| **Gradient boosting** | **0.704**: best, and chosen as the final model |
| Random forest | 0.702: virtually tied, but about 7× slower to train |
| Decision tree | 0.680 |
| Logistic regression (baseline) | 0.640 |
| Support vector machine | 0.626 (trained on a sample) |
| K-nearest neighbours | 0.620 (trained on a sample) |
| Neural network | 0.541 (trained on a sample) |

**Why gradient boosting wins:** claim risk doesn't change in straight lines. For example, it drops sharply after a car's first year, and it leaps once a driver's no-claims rating passes into penalty territory. Tree-based models capture these patterns naturally; simpler models can't.

I also built one business rule into the final model: **a worse no-claims record can never lower a customer's predicted risk.** This keeps the model explainable for pricing.

### 3. What drives claim risk

![How each factor changes predicted claim risk](fig_12_partial_dependence.png)

- **No-claims (bonus-malus) rating:** risk rises steadily as the rating worsens, then **jumps sharply once it passes 100 (penalty territory)**, to about four times the risk at the best rating.
- **Vehicle age:** cars in their **first year** carry the most risk, possibly because they're more fully insured and more likely to be claimed on for small damage. Risk falls for older cars.
- **Driver age:** young drivers claim more, but in France new drivers *start* on a penalty rating, so most of that risk is already captured by the no-claims rating.
- **Brand, region, engine power and urban density** add smaller refinements.

### 4. The business payoff: a smarter referral rule

![Referral rule: claimants caught by reviewing the riskiest policies first](fig_13_referral_gains.png)

| If underwriters review the riskiest… | …they catch this share of future claimants | Compared with random review |
|---|---|---|
| 10% of applications | **30%** | **3× better** |
| 20% of applications | **45%** | **2.2× better** |
| 30% of applications | **57%** | **1.9× better** |

Among the riskiest 10% of applications, about **1 in 7 will claim**, against 1 in 20 across the whole portfolio.

### 5. Claim size can't be predicted at the point of sale

A model to predict claim cost did no better than simply assuming every claim costs the median amount: both are off by about €1,270 per claim on average. A model flagging potential large claims (over €4,862) was only modestly better than chance.

**The cost of a claim depends on what happens in the incident** (injuries, third parties, repair costs), not on who the customer is.

---

## Findings and recommendations

> **1. Use the model to focus expert underwriting.** Send the riskiest 10–20% of applications, by model score, to senior underwriters, and fast-track the rest. Set the cut-off to match the team's capacity. This roughly doubles to triples the share of risky customers that get expert attention, without adding staff.

> **2. Refine pricing with the strongest risk signals.** The no-claims rating and vehicle age carry the most predictive weight, and a penalty rating marks a clear step up in risk. Pricing within rating bands can use the model's risk ranking to charge safer customers less and riskier ones more.

> **3. Plan claims operations around volume, not prediction.** Most claims are small and similar in cost (about €1,170), so they suit fast-track, standardised handling. Large claims can't be predicted at sale, so large-claim triage should use information captured when the claim is first reported.

> **4. Keep humans in the loop.** The model ranks risk; it doesn't decide. Underwriters should keep the final say, with the model's reasons visible to them.

## Next steps

- **Predict the number of claims, not just yes/no,** allowing properly for time on cover. This is the standard actuarial approach for setting premiums.
- **Check that predicted probabilities are well calibrated,** so they can feed directly into prices.
- **Test the model on newer data**, and monitor it over time for drift and for fairness, for example how age-related factors affect different customer groups.
- **Build a large-claim triage model using claim-notification details** (type of incident, injuries reported, third parties involved), which is where cost signals actually live.
- **Pilot the referral rule** with a small underwriting team and measure turnaround time, hit rate and loss ratio, before and after.

## Outline of project

| File | Contents |
|---|---|
| [capstone_eda_baseline.ipynb](capstone_eda_baseline.ipynb) | Data quality checks and cleaning, outlier analysis, feature engineering, exploratory charts, logistic regression baseline |
| [capstone_model_comparison.ipynb](capstone_model_comparison.ipynb) | Statistical tests, seven models tuned with grid search and cross-validation, model interpretation, referral rule, claim-size models, conclusions |
| `fig_*.png` | Charts used in this report and the notebooks |
| `freMTPL2freq.zip`, `freMTPL2sev.csv` | The two datasets (the policy file is zipped to meet GitHub's file-size limit) |

## Contact and further information

Kanishka Singh. Contact via GitHub: [kanishkamech-AtlasQP](https://github.com/kanishkamech-AtlasQP)
