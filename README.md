# Predicting Motor Insurance Claims at the Point of Underwriting

**Kanishka Singh** · UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence · Capstone Project

**Jupyter notebooks:**
1. [capstone_eda_baseline.ipynb](capstone_eda_baseline.ipynb): data cleaning, exploratory analysis and a baseline pricing model
2. [capstone_model_comparison.ipynb](capstone_model_comparison.ipynb): statistical inference, model comparison, the final model and business findings

---

## Executive summary

**The question:** when an insurer sells a car insurance policy, can it tell, using only what it knows on day one, which customers will claim most often, and how expensive their claims will be?

**The answer:** partly. *How often* a customer claims can be predicted usefully. *How much* a claim will cost cannot.

- Using 678,013 real French motor policies, the best model (**gradient boosting**) ranks customers by claim risk clearly better than the industry-standard pricing model it was compared with.
- **If underwriters reviewed only the 10% of new business that the model rates riskiest, they would see 29% of all future claims, nearly three times what random checking would find.** Reviewing the riskiest 20% would find 42% of claims.
- The strongest warning signs are **a poor no-claims record** (drivers on a penalty rating claim about 5½ times as often as those on the best rating), **a brand-new vehicle** (about 1½ times as often), and **driver age**: the very youngest drivers claim most, and drivers around 30 claim least.
- **Claim size could not be predicted** from policy information. Most claims cost about €1,170, but a rare few cost hundreds of thousands. What drives cost is what happens in the accident, which is only known after the claim arrives.

**What this means for an insurer:** use day-one data to price fairly and to focus expert underwriting where it matters, and plan claims handling around a steady flow of standard-sized claims, with large claims identified when they're reported, not at sale.

---

## Rationale: why this matters

An insurer must set a price and decide how much scrutiny each application gets *before* it knows who will claim. Getting this wrong is costly:

- **Unfair pricing:** safe drivers end up subsidising risky ones, and good customers leave for cheaper competitors.
- **Wasted expert time:** experienced underwriters spend time on low-risk applications while risky ones slip through.
- **Claims teams caught short:** without knowing what's coming, claims capacity is hard to plan.

Having led insurance operations teams for many years, I see slow turnaround and high volumes of small claims as everyday challenges. This project tests how far day-one data can help with both.

## Research question

Using only information available when a motor insurance policy is sold, can we predict:
1. **how often each policyholder is likely to claim**, and
2. **how expensive their claims are likely to be?**

## Data sources

Two linked public datasets from a French motor insurance portfolio (freMTPL2), joined using the policy number. Both are in the [`data/`](data) folder.

| Dataset | What it contains | Size |
|---|---|---|
| [freMTPL2freq](https://www.openml.org/d/41214) | One row per policy: driver age, vehicle age, power, brand and fuel, no-claims (bonus-malus) rating, area, region, population density, time on cover, number of claims | 678,013 policies |
| [freMTPL2sev](https://www.openml.org/d/41215) | One row per claim: the amount paid | 26,639 claims |

Only **5% of policies made a claim**, and policies were on cover for different lengths of time (on average about half a year). Claim amounts are extremely uneven: the median claim is €1,172 and 80% are under €1,500, but the largest is over €4 million, and the top 1% of claims make up 38% of total cost.

## Methodology

1. **Cleaning:** the data had no missing values or duplicate policies. I corrected recording errors (1,224 policies on cover for more than a year), capped a handful of implausible values (up to 16 claims on one policy, vehicles aged 100), and set aside 195 claims that couldn't be matched to a policy.
2. **Exploration:** charts of claim rates by each customer and vehicle characteristic.
3. **A fair comparison of policies on cover for different lengths of time.** A policy on cover for a full year has twice the opportunity to claim of one on cover for six months, but an insurer doesn't know at sale how long a customer will stay.
   So every model predicts **claims per year of cover**, and each policy counts in proportion to its time on cover. This is the standard actuarial approach (a Poisson model with an "exposure offset"). It means time on cover is accounted for but never used to *predict* risk.
4. **Statistical inference:** a standard insurance pricing model (Poisson GLM) shows how much each factor raises or lowers the claim rate, with **95% confidence intervals** and significance tests.
5. **Modelling:** four prediction methods were compared against charging everyone the same rate:
   - a Poisson GLM (the industry-standard baseline)
   - a decision tree
   - a random forest
   - gradient boosting

   Each was **fine-tuned automatically (grid search)** and checked on several different slices of the data (**cross-validation**). All were then scored once on 135,603 policies they had never seen.
6. **Interpretation:** which factors drive risk, and how a model could be used in a real underwriting workflow.

### How the models were scored, in plain terms

Because 95% of customers never claim, a "model" that predicts *no one will claim* is 95% accurate, and useless. So accuracy is the wrong yardstick.

The main measure is the **Gini coefficient**, which asks: *if we line customers up from lowest to highest predicted risk, how unevenly are the claims spread along that line?*
- **0** means no better than charging everyone the same price.
- **Higher** means the model concentrates claims among the customers it flags as risky.

It's widely used in insurance pricing, and it counts each customer by their time on cover, so short-term policies don't distort it.

I also report the operational view: **what share of future claims a referral team would see** if it reviewed only the riskiest 10%, 20% or 30% of business.

## Results

### 1. Clear risk patterns exist, and they are statistically real

![Claim frequency by rating factor](images/fig_04_claim_frequency_by_factor.png)

![Claim-rate relativities with 95% confidence intervals](images/fig_10_glm_relativities_ci.png)

Allowing for all other factors at once, compared with a typical customer in each group:

| Factor | Effect on claim rate (per year of cover) |
|---|---|
| **No-claims (bonus-malus) rating:** the strongest factor | Rises steadily as the rating worsens, to **5.5×** for drivers on a penalty rating (above 100), compared with the best rating |
| **Vehicle age** | Cars in their **first year: 1.6×**; cars 15+ years old: 0.7× (compared with 5–9-year-old cars) |
| **Driver age** (a U-shape) | **18–21: 1.5×**; lowest at 26–30 (0.9×); higher again from age 41 (1.3–1.4×), compared with ages 31–40 |
| Region, population density, brand, engine power, fuel | Smaller but significant effects |
| **Claim size** | No significant difference by area; the median claim is **exactly €1,172 in every area** |

All of these effects are statistically significant: the 95% confidence intervals exclude "no effect", and every factor passes a significance test (p < 0.001).

### 2. Gradient boosting is the best model

![Model comparison](images/fig_11_model_comparison.png)

| Model | Gini on unseen policies (higher = better) | Share of claims from the riskiest 20% of business |
|---|---|---|
| **Gradient boosting** | **0.328**: best, chosen as the final model | **42%** |
| Random forest | 0.320 | 42% |
| Decision tree | 0.303 | 42% |
| Poisson GLM (industry-standard baseline) | 0.265 | 37% |
| Flat rate (everyone pays the same) | 0 | 20% |

Cross-validated and test results agree closely, so the ranking is reliable.

**Why gradient boosting wins:** claim risk doesn't change in neat, even steps. It drops sharply after a car's first year, leaps once a driver's rating passes into penalty territory, and follows a U-shape with age. Tree-based models capture these patterns, and how factors combine, automatically.

I also built one business rule into the final model: **a worse no-claims record can never lower a customer's predicted risk.** This keeps it explainable for pricing.

The GLM remains easier to explain and to file as a rating plan, so a practical approach is to use gradient boosting to find the segments that matter, then build them into the GLM.

### 3. What drives claim risk

![How each factor changes predicted claim frequency](images/fig_13_partial_dependence.png)

- **No-claims rating:** predicted claims per year rise from about 0.09 at the best rating to about 0.31 on a penalty rating, roughly **3½×**.
- **Vehicle age:** brand-new cars are predicted at about **double** the claim rate of cars just a year older. The rate falls further after about 12 years.
- **Driver age:** highest around 20, lowest around 30, and higher again from the mid-40s. Young drivers' risk is partly captured already by their starting penalty rating.
- **Brand, region, population density, power and fuel** add smaller refinements.

### 4. The business payoff: a smarter referral rule

![Referral rule: claims caught by reviewing the riskiest applications first](images/fig_14_referral_gains.png)

| If underwriters review the riskiest… | …they see this share of future claims | Compared with random review |
|---|---|---|
| 10% of business | **29%** | **2.9× better** |
| 20% of business | **42%** | **2.1× better** |
| 30% of business | **53%** | **1.8× better** |

The riskiest 10% of business claims about **0.30 times per year, three times the portfolio average** (0.10).

### 5. Claim size can't be predicted at the point of sale

A model to predict claim cost did no better than simply assuming every claim costs the median amount: both are off by about €1,270 per claim on average. A model flagging potential large claims (over €4,862) was barely better than chance.

**The cost of a claim depends on what happens in the incident** (injuries, third parties, repair costs), not on who the customer is.

---

## Findings and recommendations

> **1. Use the model to focus expert underwriting.** Send the riskiest 10–20% of applications, by model score, to senior underwriters, and fast-track the rest. Set the cut-off to match the team's capacity. Reviewing just 10% of business would put nearly a third of future claims in front of the most experienced people, without adding staff.

> **2. Refine pricing with the strongest risk signals.** The no-claims rating and vehicle age carry the most weight, and driver age matters in a U-shape, not a straight line. Gradient boosting can show which customer segments the current rating plan under- or over-prices.

> **3. Plan claims operations around volume, not prediction.** Most claims are small and similar in cost (about €1,170), so they suit fast-track, standardised handling. Large claims can't be predicted at sale, so large-claim triage should use information captured when the claim is first reported.

> **4. Keep humans in the loop.** The model ranks risk; it doesn't decide. Underwriters keep the final say, with the main risk factors visible to them.

## Next steps

- **Combine frequency and cost into an expected annual claim cost** per customer (a "pure premium" model), the basis for setting prices.
- **Check calibration**, so predicted claim rates can feed directly into premiums.
- **Test on newer data**, and monitor over time for drift and for fairness, for example how age-related factors affect different customer groups.
- **Build large-claim triage on claim-notification details** (type of incident, injuries, third parties), which is where cost signals actually live.
- **Pilot the referral rule** with a small underwriting team and measure turnaround time, hit rate and loss ratio, before and after.

## Outline of project

```
motor-claims-prediction/
├── README.md                         this report
├── capstone_eda_baseline.ipynb       Notebook 1: cleaning, EDA, baseline Poisson GLM
├── capstone_model_comparison.ipynb   Notebook 2: inference, model comparison, final model, business findings
├── requirements.txt                  Python packages needed to run the notebooks
├── data/
│   ├── freMTPL2freq.zip              policy data (zipped to meet GitHub's file-size limit)
│   └── freMTPL2sev.csv               claim amounts
└── images/                           all charts used in the notebooks and this report
```

**To run:** `pip install -r requirements.txt`, then open the notebooks in order. They read from `data/` and save charts to `images/`.

## Contact and further information

Kanishka Singh. Contact via GitHub: [kanishkamech-AtlasQP](https://github.com/kanishkamech-AtlasQP)
