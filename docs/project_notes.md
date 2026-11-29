# Project Notes

## 1. Project Summary

**Project:** Causal Uplift Modeling for Retail SMS Promotions

**Dataset:** X5 RetailHero Uplift Modeling dataset

**Objective:** Estimate heterogeneous treatment effects of SMS promotions and evaluate customer-targeting policies that prioritize incremental conversions.

The project uses randomized experiment data and historical customer purchase behavior to compare T-Learner and X-Learner approaches.

This is an independent portfolio project developed locally using Python, PySpark, and LightGBM.

## 2. Dataset Reference

The project uses five source CSV files:

| File | Rows | Description |
|---|---:|---|
| `clients.csv` | 400,162 | Customer demographics and loyalty information |
| `purchases.csv` | 45,786,568 | Historical purchase line items |
| `products.csv` | 43,038 | Product attributes |
| `uplift_train.csv` | 200,039 | Randomized treatment assignment and conversion outcome |
| `uplift_test.csv` | 200,123 | Customer identifiers for the test dataset |

The original datasets are not included in the GitHub repository.

Expected local location:

```text
data/raw/
```

## 3. Notebook Workflow

| Notebook | Purpose |
|---|---|
| `00_environment_setup.ipynb` | Environment and dependency verification |
| `01_data_understanding.ipynb` | Dataset structure, schemas, and initial validation |
| `02_exploratory_data_analysis.ipynb` | Customer, transaction, product, and experiment exploration |
| `03_feature_engineering.ipynb` | PySpark transaction aggregation and customer-level features |
| `04_randomized_experiment_analysis.ipynb` | Treatment effect estimation and covariate balance |
| `05_propensity_baseline.ipynb` | Control-group conversion prediction baseline |
| `06_t_learner.ipynb` | T-Learner training and CATE estimation |
| `07_x_learner.ipynb` | X-Learner second-stage modeling and CATE estimation |
| `08_uplift_evaluation.ipynb` | Uplift curves, AUUC/Qini metrics, and decile analysis |
| `09_marketing_policy_optimization.ipynb` | Targeting policies, economics, bootstrap, and subgroup analysis |
| `10_technical_audit.ipynb` | Leakage, model, prediction, artifact, and repository checks |

The notebooks document the analytical workflow and preserve the executed results.

## 4. Key Dataset and Feature Engineering Findings

- Purchase history contains 45,786,568 line items.
- Line items aggregate into 8,045,229 distinct transactions.
- Customer-level features were generated for 400,162 customers.
- All 200,039 training experiment customers matched to the engineered feature dataset.
- Purchase history spans 2018-11-21 to 2019-03-18.
- The feature reference date is 2019-03-19.
- The processed customer feature dataset contains 33 columns, including the customer identifier.

Important feature groups include RFM metrics, transaction behavior, purchase frequency, product diversity, brand preferences, store diversity, and customer demographics.

The processed feature dataset is stored locally as:

```text
data/processed/customer_features/
```

It is not included in Git.

## 5. Experiment Findings

| Metric | Result |
|---|---:|
| Control customers | 100,058 |
| Treatment customers | 99,981 |
| Control conversion rate | 60.33% |
| Treatment conversion rate | 63.65% |
| Absolute treatment effect | +3.323 pp |
| 95% confidence interval | +2.898 to +3.748 pp |

The randomized experiment indicates a positive average treatment effect.

## 6. Model Results

### Propensity baseline

The control-group LightGBM conversion model achieved:

| Metric | Validation result |
|---|---:|
| ROC-AUC | 0.7821 |
| PR-AUC | 0.8451 |
| Log loss | 0.5447 |
| Brier score | 0.1844 |

This model provides a predictive baseline for conversion without treatment.

### Uplift models

Both uplift models were evaluated on the same 40,008-customer validation sample.

| Metric | T-Learner | X-Learner |
|---|---:|---:|
| Custom AUUC | 949.07 | 938.14 |
| Custom Qini area | 284.15 | 273.22 |
| Top-decile observed uplift | 11.31 pp | 11.39 pp |
| 40% targeting: estimated incremental conversions | 975.39 | 845.97 |
| 60% targeting: estimated incremental conversions | 1,109.67 | 1,126.88 |

The T-Learner achieved higher overall custom AUUC and Qini area, while the X-Learner produced slightly higher observed uplift in the top decile.

These results do not establish which model will perform better in a future campaign.

## 7. Policy Evaluation Findings

At 30% targeting:

| Policy | Estimated incremental conversions |
|---|---:|
| T-Learner | 871.08 |
| X-Learner | 868.81 |
| Random targeting | 398.94 |

The model-ranked policies concentrated more estimated incremental conversions in the selected customer group than random targeting.

A split-sample robustness check selected an 80% T-Learner targeting policy on the selection subset. On the separate evaluation subset, the estimated uplift was approximately 3.49 percentage points.

The split-sample analysis is a secondary robustness check, not a final untouched confirmatory test.

## 8. Marketing Economics

The economic analysis uses hypothetical assumptions:

- SMS cost per targeted customer: 0.05 monetary units.
- Net contribution per incremental conversion: 5.00 monetary units.

Sensitivity analysis examines alternative SMS costs and contribution assumptions.

These inputs are not provided by the original dataset. Economic results should therefore be interpreted as illustrative scenarios rather than actual campaign profitability.

## 9. Subgroup Findings

Exploratory analysis was performed across age, gender, and purchase-frequency groups.

Treatment-by-subgroup interaction tests used logistic regression with robust standard errors and Bonferroni correction.

No statistically significant evidence of treatment-effect heterogeneity was established after correction.

The descriptive differences across subgroups are exploratory and should not be treated as confirmed targeting rules.

## 10. Important Local Artifacts

### Processed data

- `data/interim/transactions/`
- `data/processed/customer_features/`
- `data/processed/t_learner_validation_predictions.parquet`
- `data/processed/x_learner_validation_predictions.parquet`
- `data/processed/t_learner_uplift_curve.parquet`
- `data/processed/x_learner_uplift_curve.parquet`

These are local generated artifacts and are excluded from Git.

### Trained models

The following model files are included in the repository:

- `models/propensity_baseline.joblib`
- `models/t_learner_control_model.joblib`
- `models/t_learner_treatment_model.joblib`
- `models/x_learner_tau_control_model.joblib`
- `models/x_learner_tau_treatment_model.joblib`

### Reports

The `reports/` directory contains experiment summaries, model metrics, policy comparisons, economic sensitivity analysis, subgroup results, EDA documentation, and figures.

## 11. Reproduction Notes

1. Use Python 3.12.5 and install the pinned dependencies from `requirements.txt`.
2. Obtain the X5 RetailHero dataset separately.
3. Place the five original CSV files under `data/raw/`.
4. Open the repository in VS Code and select the project virtual environment.
5. Execute the notebooks in numerical order.
6. Allow PySpark to generate the intermediate and processed Parquet datasets.
7. Model training and evaluation notebooks use the saved feature and prediction artifacts generated by earlier stages.

The purchase-history file is approximately 4.26 GB. Avoid loading the complete file into Pandas; use the documented PySpark workflow.

## 12. Interpretation Reminders

- The average treatment effect is estimated from randomized treatment assignment.
- CATE values are model estimates, not observed individual treatment effects.
- Uplift metrics assess ranking and group-level targeting performance.
- Bootstrap intervals quantify validation-sample uncertainty conditional on fitted scores.
- Policy economics depend on hypothetical assumptions.
- The validation sample has been used for model selection and policy analysis.

For detailed methodological decisions and limitations, see `docs/project_decisions.md`.