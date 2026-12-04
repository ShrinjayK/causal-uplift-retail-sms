# Causal Uplift Modeling for Retail SMS Campaigns

## Project Overview

This project investigates how randomized experiment data and customer purchase histories can be used to estimate the incremental impact of SMS promotions in a retail loyalty program.

The central business question is:

**Which customers should receive an SMS promotion to maximize incremental conversions while reducing unnecessary campaign spend?**

Rather than predicting which customers are most likely to purchase, the project focuses on estimating how customer behavior may change as a result of receiving a promotion.

The workflow covers randomized experiment analysis, customer-level feature engineering, uplift modeling, model evaluation, and marketing policy optimization.

## Business Context

A customer who purchases after receiving an SMS may have purchased even without the promotion. Targeting customers based only on their likelihood to purchase can therefore waste marketing resources on customers who would have converted anyway.

Uplift modeling addresses a different question: how much does treatment change the probability of conversion?

The project compares two meta-learners:

- **T-Learner:** Estimates treatment and control outcome probabilities separately, then calculates their difference.
- **X-Learner:** Uses imputed treatment effects and second-stage models to estimate conditional treatment effects.

The resulting estimates support customer ranking and campaign targeting decisions.

## Dataset

The project uses the X5 RetailHero Uplift Modeling dataset.

### Obtain the data

Download the dataset from the X5 RetailHero competition on `ods.ai`:

https://ods.ai/competitions/x5-retailhero-uplift-modeling/data

Required files

Place the following CSV files in this directory:

clients.csv

purchases.csv

products.csv

uplift_train.csv

uplift_test.csv

Data availability

The original dataset and all derived datasets are excluded from this GitHub repository due to dataset size and distribution considerations.

You must obtain the dataset separately and place the CSV files here before running the notebooks.
The dataset contains five source tables:

| Dataset | Approximate records | Purpose |
|---|---:|---|
| Clients | 400,162 | Customer demographics and loyalty information |
| Purchases | 45.8 million line items | Historical transaction and product activity |
| Products | 43,038 | Product attributes and categories |
| Uplift train | 200,039 | Randomized treatment assignment and conversion outcome |
| Uplift test | 200,123 | Customer identifiers for the competition test set |

The original CSV files are excluded from this repository. Users must obtain the dataset separately and place the files in `data/raw/`.

## Technical Approach

### 1. Data understanding and exploratory analysis

- Audited source tables, schemas, record counts, and data quality.
- Examined customer demographics, transaction behavior, and product activity.
- Identified data characteristics relevant to feature engineering.

### 2. Customer feature engineering

Used PySpark to process the large purchase-history dataset and create customer-level features, including:

- Recency, frequency, and monetary value.
- Average transaction value and purchase quantities.
- Customer activity and purchase history.
- Store, product, brand, and category diversity.
- Product preference and purchasing behavior.
- Cleaned demographic and loyalty features.

Features were constructed using the documented pre-treatment observation window to avoid incorporating post-treatment information.

### 3. Randomized experiment analysis

Analyzed treatment and control groups to estimate the average treatment effect and assess baseline feature balance.

### 4. Propensity baseline

Built a LightGBM control-group conversion model as a predictive baseline.

This estimates the probability of conversion without treatment; it is not a treatment-assignment propensity score.

### 5. Uplift modeling

Implemented T-Learner and X-Learner models using LightGBM.

Hyperparameters were tuned using Optuna, and both approaches were evaluated on the same validation split.

### 6. Uplift evaluation

Compared model rankings using:

- Cumulative uplift curves.
- AUUC and Qini-based metrics.
- Decile-level observed uplift.
- Targeting efficiency and estimated incremental conversions.

An independent check using scikit-uplift confirmed the same relative model ranking.

### 7. Marketing policy optimization

Evaluated targeting policies at different customer-selection percentages.

The analysis includes:

- Targeted versus non-targeted customer volumes.
- Estimated incremental conversions.
- Bootstrap confidence intervals.
- Economic sensitivity analysis.
- Split-sample policy evaluation.
- Exploratory subgroup robustness and interaction tests.

## Key Results

## Visual Results

### Randomized Experiment

![Experiment conversion rates](reports/figures/experiment_conversion_rates.png)

### Model Feature Importance

![Propensity model feature importance](reports/figures/propensity_feature_importance.png)

### Uplift Model Comparison

![Cumulative uplift comparison](reports/figures/uplift_cumulative_gain_comparison.png)

![Uplift by decile](reports/figures/uplift_decile_comparison.png)

![Targeting efficiency](reports/figures/uplift_targeting_efficiency.png)

### Estimated Treatment Effects

![T-Learner CATE distribution](reports/figures/t_learner_cate_distribution.png)

![X-Learner CATE distribution](reports/figures/x_learner_cate_distribution.png)

### Randomized experiment

| Metric | Result |
|---|---:|
| Control conversion rate | 60.33% |
| Treatment conversion rate | 63.65% |
| Absolute treatment effect | +3.32 percentage points |
| 95% confidence interval | +2.90 to +3.75 percentage points |
| p-value | 6.62 × 10⁻⁵³ |

The randomized experiment showed a positive average treatment effect.

### Uplift model comparison

| Metric | T-Learner | X-Learner |
|---|---:|---:|
| Custom AUUC | 949.07 | 938.14 |
| Custom Qini area | 284.15 | 273.22 |
| Top-decile observed uplift | 11.31 pp | 11.39 pp |
| Estimated incremental conversions at 40% targeting, relative to the full validation population | 975.39 | 845.97 |
| Estimated incremental conversions at 60% targeting, relative to the full validation population | 1,109.67 | 1,126.88 |

The T-Learner achieved higher overall AUUC and custom Qini area. The X-Learner had slightly higher observed uplift in the top decile and a higher estimated incremental conversion count at 60% targeting.

These results illustrate why model selection should consider the intended targeting policy rather than relying on a single metric.

### Policy evaluation

At 30% targeting:

| Policy | Estimated incremental conversions |
|---|---:|
| T-Learner | 871.08 |
| X-Learner | 868.81 |
| Random targeting | 398.94 |

The modeled policies concentrated substantially more estimated incremental conversions in the selected customer group than random targeting.

These are validation-sample estimates, not guaranteed future campaign outcomes.

## Illustrative Marketing Economics

The project includes an economic scenario analysis using hypothetical assumptions:

- SMS cost per targeted customer: 0.05 monetary units.
- Net contribution per incremental conversion: 5.00 monetary units.

These values are illustrative, not actual X5 campaign costs or margins. The dataset does not provide the financial inputs required to establish real campaign profitability.

The analysis explores how policy rankings and net contribution change under different assumptions.

## Technology Stack

- Python
- PySpark
- Pandas and NumPy
- LightGBM
- Optuna
- scikit-learn
- scikit-uplift
- SciPy and Statsmodels
- Matplotlib
- Jupyter notebooks in VS Code

## Repository Structure

```text
causal-uplift-retail-sms/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/ShrinjayK/causal-uplift-retail-sms
cd causal-uplift-retail-sms
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Obtain the X5 RetailHero dataset separately and place the five CSV files in:

```text
data/raw/
```

The expected files are:

- `clients.csv`
- `purchases.csv`
- `products.csv`
- `uplift_train.csv`
- `uplift_test.csv`

### 5. Run the notebooks

Open the repository in VS Code, select the project Python environment, and execute the notebooks in numerical order.

The purchase-history dataset is large. Feature engineering uses PySpark and saves intermediate and processed datasets as Parquet files.

## Limitations

- Individual customer treatment effects cannot be directly observed because each customer receives only one experimental condition.
- Uplift curves and decile comparisons evaluate ranking and group-level policy performance; they do not establish individual-level causal effect accuracy.
- Bootstrap intervals quantify validation-sample uncertainty, not model-training uncertainty.
- Subgroup analyses are exploratory. Interaction tests did not establish statistically significant treatment-effect heterogeneity after multiple-testing correction.
- The exact campaign calendar date has not been independently verified.
- Economic conclusions depend on hypothetical cost and contribution assumptions.
- The validation set has been used for model comparison and policy analysis; it is not an untouched final confirmatory holdout.

## Technical Audit

A technical audit was completed covering:

- Pre-treatment feature construction and future-date exclusions.
- Experiment-to-feature joins and customer uniqueness.
- Reproduction of the original train/validation split.
- Model loading and feature-schema consistency.
- Saved prediction integrity.
- T-Learner and X-Learner first-stage prediction consistency.
- Policy economics calculation reproducibility.
- Git exclusion of the original CSV datasets.

The audit confirmed consistency of the saved project artifacts and documented implementation. It does not establish causal model correctness beyond the randomized experiment and available validation-based evaluation.

## License

The code in this repository is released under the MIT License (see the LICENSE file).

The X5 RetailHero dataset is not included in this repository and is not covered by this license. It is provided by X5 Retail Group via ODS.ai and is subject to the terms on the competition page: https://ods.ai/competitions/x5-retailhero-uplift-modeling

To reproduce the results, download the dataset from the link above and place it in the `data/` folder.

---

*This is an independent portfolio project using the X5 RetailHero dataset. It is not an official X5 Group product or deployment.*
