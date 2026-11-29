# Project Decisions and Methodology

## 1. Project Scope

- **Project:** Causal Uplift Modeling for Retail SMS Promotions.
- **Dataset:** X5 RetailHero Uplift Modeling dataset.
- **Objective:** Estimate heterogeneous treatment effects and evaluate customer-targeting policies for SMS promotions.
- **Environment:** Local macOS development using VS Code.
- **Processing:** PySpark for large-scale transaction processing; Pandas, NumPy, and LightGBM for modeling and evaluation.
- **Project type:** Independent personal portfolio project, not a production deployment.

The project focuses on estimating incremental conversion effects rather than simply predicting which customers are most likely to purchase.

## 2. Data Processing

- The original purchases dataset contains approximately 45.8 million line items.
- Purchase data is processed using PySpark rather than loading the complete dataset into Pandas.
- Transactions are identified by `client_id` and `transaction_id`.
- Transaction value is aggregated using the maximum `purchase_sum` per transaction because the transaction total is repeated across line items.
- Intermediate and processed datasets are stored in Parquet format.
- Original CSV datasets are excluded from Git version control.

The training experiment contains 200,039 customers, while the test dataset contains 200,123 customer identifiers.

## 3. Feature Engineering

Customer-level features include:

- Recency, frequency, and monetary value.
- Average, maximum, and standard deviation of transaction value.
- Purchase quantities and line-item activity.
- Customer purchase history and active purchase days.
- Store, product, brand, and category diversity.
- Own-brand and alcohol purchasing shares.
- Demographic and loyalty-related attributes.

Data handling decisions:

- Ages outside the range 18–100 are treated as missing.
- An `age_invalid_flag` is retained to identify invalid or unavailable age values.
- Missing or unknown gender values are represented by the category `U`.
- Undefined product quantity shares are set to zero.
- Standard deviation of transaction value is set to zero for customers with insufficient transaction history.

**Feature reference date:** 2019-03-19.

The transaction audit confirmed that the latest purchase occurred on 2019-03-18 23:40:03, with no transactions after the reference date.

Future redemption dates are excluded from redemption-derived features. The exact campaign calendar date has not been independently established, so the pre-treatment assumption is based on the dataset documentation and observed data chronology.

## 4. Randomized Experiment Analysis

- `treatment_flg` identifies randomized treatment assignment.
- `target` represents the binary conversion outcome.
- Treatment and control conversion rates are compared to estimate the average treatment effect.
- Numerical covariate balance is assessed using standardized mean differences.
- Gender balance is assessed using a categorical chi-square test.

The observed experiment results were:

| Metric | Result |
|---|---:|
| Control customers | 100,058 |
| Treatment customers | 99,981 |
| Control conversion rate | 60.33% |
| Treatment conversion rate | 63.65% |
| Absolute treatment effect | +3.323 pp |
| 95% confidence interval | +2.898 to +3.748 pp |
| Two-sided p-value | 6.62 × 10⁻⁵³ |

The experiment showed a statistically significant positive average treatment effect.

## 5. Modeling Decisions

### Propensity baseline

A LightGBM binary classifier was trained using control-group customers to estimate:

\[
P(Y=1 \mid X, W=0)
\]

This is a control-group conversion risk model, not a treatment-assignment propensity score.

### T-Learner

- Separate LightGBM outcome models are trained on treatment and control customers.
- Conditional average treatment effects are estimated as:

\[
\hat{\tau}(X)=\hat{\mu}_1(X)-\hat{\mu}_0(X)
\]

### X-Learner

- The first-stage outcome models are reused from the T-Learner.
- Imputed treatment effects are constructed separately for treatment and control customers.
- Two second-stage LightGBM regression models estimate the imputed effects.
- The final estimate combines the two models using the known randomized treatment allocation probability of 0.5.

Both meta-learners were implemented manually using LightGBM, rather than through EconML.

Optuna was used for hyperparameter tuning of the propensity baseline and T-Learner outcome models. The X-Learner second-stage models use the documented LightGBM configuration.

**Interpretation:** Model outputs represent estimated conditional average treatment effects (CATE). Individual treatment effects cannot be directly observed because each customer receives only one experimental condition.

## 6. Validation and Uplift Evaluation

- A stratified 80/20 train-validation split was created using the joint treatment and outcome groups.
- The same split was used for T-Learner and X-Learner comparisons.
- The validation sample contains 40,008 customers.
- The original validation membership was independently reconstructed and matched exactly across all 40,008 customer identifiers.
- Validation data was used for model comparison, uplift evaluation, and policy analysis. It is not an untouched final confirmatory holdout.

Evaluation includes:

- Cumulative uplift curves.
- Custom AUUC and Qini-related metrics.
- Independent scikit-uplift metrics.
- Decile-level observed uplift.
- Targeting efficiency and estimated incremental conversions.

The custom cumulative curve estimates incremental conversions among the top-ranked customers using the observed treatment-control conversion-rate difference within each selected group.

These metrics evaluate ranking and group-level policy performance. They do not establish the accuracy of individual CATE predictions or campaign profitability.

## 7. Marketing Policy and Economics

Targeting policies are evaluated at different customer-selection fractions, with random targeting used as a benchmark.

Policy analysis includes:

- Number of customers targeted and not targeted.
- Treatment and control conversion rates within selected groups.
- Observed subgroup uplift.
- Estimated incremental conversions.
- SMS volume reduction.
- Bootstrap confidence intervals.
- Split-sample policy evaluation.
- Economic sensitivity analysis.

### Bootstrap methodology

- Bootstrap resampling is performed on validation observations.
- Customers are resampled with replacement, and the selected policy group is evaluated in each replicate.
- The reported interval represents validation-sample sampling uncertainty conditional on the fitted model scores.
- It does not capture model-training uncertainty or guarantee future campaign performance.

### Economic assumptions

The dataset does not supply actual SMS delivery costs or net contribution margins.

The illustrative economic analysis uses:

- SMS cost per targeted customer: 0.05 monetary units.
- Net contribution per incremental conversion: 5.00 monetary units.

Incremental net contribution is calculated as:

\[
\text{Incremental Net Contribution}
=
(\text{Estimated Incremental Conversions}
\times \text{Assumed Net Contribution})
-
\text{SMS Campaign Cost}
\]

These assumptions are hypothetical. Results are scenario-based estimates, not actual X5 campaign profitability.

The preferred targeting policy depends on the economic assumptions and the selected targeting fraction.

## 8. Feature Leakage and Technical Audit

The completed technical audit verified:

- Transaction history ends before the feature reference date.
- No engineered customer features contain post-reference-date purchase activity.
- Future redemption dates are excluded from redemption-derived features.
- No negative issue-age, redemption-age, or purchase-recency values were detected.
- Experiment customers join successfully to the engineered feature dataset.
- Customer identifiers are unique in the audited experiment and feature datasets.
- The original train-validation split was reproduced exactly.
- All saved models load successfully.
- Model feature names and ordering match the reconstructed model input matrix.
- Saved predictions satisfy the corresponding T-Learner and X-Learner calculations.
- X-Learner first-stage predictions match the reused T-Learner predictions.
- Saved policy economics calculations were independently reproduced.
- Raw CSV datasets are excluded from Git tracking.

The audit establishes consistency of the documented implementation and saved artifacts. It does not independently establish causal model correctness beyond the randomized experiment and available validation-based evaluation.

## 9. Uplift Evaluation Metric Audit

The custom evaluation implementation uses the following conventions:

1. Customers are ranked in descending order of estimated CATE.
2. For each cumulative selection group, observed uplift is calculated as the treatment conversion rate minus the control conversion rate.
3. Cumulative incremental conversions are estimated by multiplying this uplift by the number of selected customers.
4. The origin is explicitly included in the cumulative curve.
5. Custom AUUC is calculated using trapezoidal integration.
6. The random baseline is a straight line from the origin to the full-population incremental-conversion estimate.
7. Custom Qini area is calculated as custom AUUC minus the random baseline area.

An independent cross-check using scikit-uplift produced:

| Model | Qini AUC | Uplift AUC |
|---|---:|---:|
| T-Learner | 0.0165 | 0.0257 |
| X-Learner | 0.0156 | 0.0247 |

Both implementations rank the T-Learner ahead of the X-Learner on the validation sample.

Absolute metric values from the custom and scikit-uplift implementations are not directly comparable because their curve definitions and normalization differ.

The custom curve is a policy-oriented cumulative incremental-conversions measure. It should not be interpreted as identical to every standard Qini implementation.

## 10. Subgroup Robustness Analysis

Exploratory subgroup analysis was conducted on the 40,008-customer validation sample across age, gender, and purchase-frequency groups.

### Observed subgroup effects

- Age-group observed uplift ranged from approximately +0.13 pp among customers with unknown or invalid age to +5.89 pp among customers aged 66–100.
- Purchase-frequency group uplift ranged from +1.55 pp among customers with 21 or more purchases to +5.06 pp among customers with 1–5 purchases.
- All three gender groups showed positive observed uplift, ranging from +2.49 pp to +3.90 pp.
- T-Learner and X-Learner average CATE estimates were broadly similar across the examined subgroups.

### Formal heterogeneity tests

Treatment-by-subgroup interaction tests were conducted using binomial generalized linear models with robust HC1 standard errors.

Bonferroni correction was applied across the three subgroup-level tests.

| Dimension | Raw p-value | Adjusted p-value |
|---|---:|---:|
| Age | 0.06652 | 0.19956 |
| Gender | 0.51496 | 1.00000 |
| Purchase frequency | 0.35633 | 1.00000 |

None of the interaction tests provided statistically significant evidence of treatment-effect heterogeneity at the 5% significance level after multiple-testing correction.

### Interpretation and limitations

Descriptive subgroup differences are exploratory and should not be presented as confirmed differences in treatment effectiveness.

The age results suggest a possible pattern, but the formal interaction test does not establish statistically significant age-related heterogeneity.

The interaction tests assess heterogeneity on the logistic regression log-odds scale, not directly on the percentage-point uplift scale. Failure to reject the null hypothesis does not prove that treatment effects are equal across groups.

The subgroup analyses use the validation sample, which has also been used for model evaluation and policy analysis. They are therefore not an independent confirmatory assessment. Reported subgroup confidence intervals are approximate and unadjusted for multiple comparisons.

The analysis supports checking model behavior across customer segments but does not establish the accuracy of individual-level treatment-effect predictions.

## 11. Reproducibility and Repository Management

- Analysis notebooks are numbered and organized in execution order.
- Reusable Python modules are maintained in `src/`.
- Trained model artifacts are stored in `models/`.
- Reports and visualizations are saved under `reports/`.
- Project decisions and notes are maintained in `docs/`.
- Original CSV datasets and generated intermediate and processed datasets are excluded from Git version control.
- The dependency environment is recorded in `requirements.txt`.

The repository is intended to document the analytical workflow and provide the code, trained models, reports, and figures needed to inspect the project without distributing the original dataset.

---

**Methodological principle:** All reported effects, model comparisons, and policy estimates should be interpreted at the level supported by the randomized experiment and validation design. No individual customer should be labeled as definitively persuadable or non-persuadable.