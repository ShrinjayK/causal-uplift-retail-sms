# Exploratory Data Analysis Report
## X5 RetailHero — Causal Uplift Modeling for Retail SMS Promotions

**Project:** Causal Uplift Modeling for Retail SMS Promotions  
**Dataset:** X5 RetailHero Uplift Modeling dataset  
**Analysis notebook:** `02_exploratory_data_analysis.ipynb`

---

## 1. Executive Summary

This report documents the exploratory analysis of the X5 RetailHero dataset used to develop a customer-level uplift modeling workflow for SMS promotion targeting.

The analysis examined customer demographics, transaction behavior, product categories, store activity, and randomized campaign outcomes.

Key findings:

- The customer dataset contains 400,162 customers.
- The purchase dataset contains 45.8 million line items, representing 8,045,229 aggregated transactions.
- Customer purchasing behavior is right-skewed across transaction frequency and monetary value.
- Customer age contains invalid and implausible values requiring cleaning.
- The randomized experiment shows a higher observed conversion rate in the treatment group than in the control group.
- All customers in the uplift training dataset have purchase history in the transaction data.

The findings informed the subsequent customer-level feature engineering and randomized experiment analysis.

## 2. Dataset Overview

The project uses five source datasets.

| Dataset | Rows | Description |
|---|---:|---|
| clients | 400,162 | Customer demographic information |
| purchases | 45,786,568 | Transaction line-item records |
| products | 43,038 | Product attributes and categories |
| uplift_train | 200,039 | Randomized treatment assignment and outcome |
| uplift_test | 200,123 | Customer IDs for the test population |

The purchase dataset is approximately 4.26 GB. PySpark was used to process it locally rather than loading the entire dataset into Pandas.

The training dataset contains:

- `client_id`: Customer identifier
- `treatment_flg`: Randomized treatment assignment
- `target`: Observed conversion outcome

The test dataset contains only `client_id`, with no observed target.

## 3. Customer Demographics

### 3.1 Age distribution

The customer dataset contains 400,162 records.

| Statistic | Age |
|---|---:|
| Mean | 46.49 |
| Median | 45 |
| 25th percentile | 33 |
| 75th percentile | 59 |
| Minimum | -7,491 |
| Maximum | 1,901 |

Age quality checks identified:

| Condition | Customers |
|---|---:|
| Missing age | 0 |
| Negative age | 96 |
| Age equal to zero | 42 |
| Age below 18 | 5,456 |
| Age above 100 | 1,049 |
| Age between 18 and 100 | 393,561 |

The extreme values are implausible and distort the mean and standard deviation.

**Final feature engineering decision:** Ages outside 18–100 are treated as missing in derived age features. An `age_invalid_flag` is retained to identify invalid or unavailable age values. Original customer records are preserved rather than dropped.

### 3.2 Gender distribution

| Gender | Customers |
|---|---:|
| Unknown (`U`) | 185,706 |
| Female (`F`) | 147,649 |
| Male (`M`) | 66,807 |

Unknown gender represents a substantial proportion of the dataset.

**Final feature engineering decision:** Preserve `U` as an explicit category rather than imputing gender.

## 4. Transaction Analysis

### 4.1 Transaction-level aggregation

The original purchase dataset contains 45,786,568 line items.

Line items were aggregated by `client_id` and `transaction_id`.

The resulting transaction-level dataset contains **8,045,229 transactions**.

Transaction value was calculated using the maximum `purchase_sum` within each transaction because this field is repeated across its constituent line items.

Additional transaction attributes included:

- Number of line items
- Total product quantity
- Transaction timestamp
- Loyalty points received and spent
- Store activity

### 4.2 Transaction value distribution

| Statistic | Transaction value |
|---|---:|
| Mean | 428.13 |
| Median | 282.00 |
| 25th percentile | 140.00 |
| 75th percentile | 533.61 |
| Maximum | 35,149.04 |

The distribution is strongly right-skewed. The mean is considerably higher than the median, indicating that relatively few high-value transactions influence the average.

Transaction value ranges:

| Transaction value | Transactions | Percentage |
|---|---:|---:|
| Below 100 | 1,327,574 | 16.50% |
| 100–249 | 2,307,555 | 28.68% |
| 250–499 | 2,219,492 | 27.59% |
| 500–999 | 1,496,991 | 18.61% |
| 1,000–1,999 | 559,862 | 6.96% |
| 2,000–4,999 | 128,721 | 1.60% |
| 5,000+ | 5,034 | 0.06% |

**Feature engineering decision:** Retain transaction values initially. Extreme values are not automatically removed or capped.

### 4.3 Transaction frequency

Customer transaction frequency also exhibits right-skewed behavior.

| Percentile | Transactions per customer |
|---|---:|
| 1st | 1 |
| 5th | 3 |
| 10th | 4 |
| 25th | 8 |
| 50th | 15 |
| 75th | 27 |
| 90th | 41 |
| 95th | 53 |
| 99th | 84 |
| 99.5th | 100 |
| 99.9th | 320 |

The average customer made approximately 20.10 transactions, compared with a median of 15.

Frequency groups:

| Frequency | Customers |
|---|---:|
| 1–5 | 60,481 |
| 6–10 | 76,690 |
| 11–20 | 116,446 |
| 21–30 | 67,246 |
| 31–50 | 55,463 |
| 51–100 | 21,819 |
| 100+ | 2,017 |

Frequent customers also have higher average total spending:

| Frequency group | Average total spend |
|---|---:|
| 1–5 | 1,963.30 |
| 6–10 | 4,309.29 |
| 11–20 | 7,751.00 |
| 21–30 | 11,526.15 |
| 31–50 | 14,733.63 |
| 51–100 | 19,873.06 |
| 100+ | 33,083.53 |

**Feature engineering decision:** Retain high-frequency customers. Extreme values are not automatically grounds for removing customers. Transformations can be considered for individual model features where appropriate.

### 4.4 Customer spending

| Statistic | Total customer spend |
|---|---:|
| Mean | 8,607.50 |
| Median | 6,111.00 |
| 25th percentile | 3,146.50 |
| 75th percentile | 11,098.95 |
| Maximum | 525,337.71 |

Average transaction value per customer:

| Statistic | Value |
|---|---:|
| Mean | 496.31 |
| Median | 394.27 |
| Maximum | 8,762.00 |

Customer spending is also right-skewed, consistent with the transaction-level findings.

## 5. Temporal Purchasing Behavior

The purchase dataset covers:

- First transaction: 21 November 2018
- Last transaction: 18 March 2019

Daily purchasing activity was aggregated to examine transaction volume, transaction value, and active customers.

Examples:

| Date | Transactions | Active customers |
|---|---:|---:|
| 22 November 2018 | 61,181 | 54,584 |
| 23 November 2018 | 65,383 | 57,777 |
| 14 March 2019 | 83,745 | 74,332 |
| 15 March 2019 | 89,300 | 78,891 |
| 18 March 2019 | 79,976 | 70,273 |

The feature engineering workflow uses **19 March 2019** as its reference date.

The latest observed purchase occurred on 18 March 2019, before that reference date.

The exact campaign calendar date has not been independently established. The pre-treatment assumption is based on the dataset documentation and observed data chronology. The reference date should therefore be understood as the documented feature engineering cutoff, not independently verified proof of the campaign date.

## 6. Product and Store Analysis

### 6.1 Product categories

The product dataset contains 43,038 products.

The observed line-item distribution across the top-level product category field (`level_1`) is:

| Category code | Line items | Distinct products |
|---|---:|---:|
| e344ab2e71 | 25,989,977 | 21,935 |
| c3d3a8e8c6 | 18,400,065 | 16,392 |
| ec62ce61e3 | 1,390,052 | 4,200 |
| Unmatched | 6,474 | 3 |

The category identifiers are encoded values rather than descriptive category names.

A small number of purchase line items did not match the product table.

Product features were subsequently constructed using product attributes, including category, brand, vendor, own-trademark, and alcohol indicators.

### 6.2 Store activity

Store-level aggregation identified variation in transaction volume and customer counts.

The 15 highest-volume stores had approximately 2,289–2,956 transactions each during the observed period.

Store identifiers are encoded, so the analysis focuses on transaction activity rather than geographic or descriptive interpretation.

## 7. Randomized Campaign Analysis

The training dataset contains 200,039 randomized customers.

### 7.1 Treatment distribution

| Group | Customers | Conversions | Conversion rate |
|---|---:|---:|---:|
| Control | 100,058 | 60,363 | 60.33% |
| Treatment | 99,981 | 63,639 | 63.65% |

### 7.2 Initial treatment effect

The observed difference in conversion rates is:

- Control conversion rate: 60.33%
- Treatment conversion rate: 63.65%
- Absolute difference: approximately **3.32 percentage points**
- Relative difference: approximately **5.51%**

This initial exploratory comparison was subsequently examined through a formal randomized experiment analysis in `04_randomized_experiment_analysis.ipynb`.

The formal analysis estimated an absolute treatment effect of +3.323 percentage points, with a 95% confidence interval of +2.898 to +3.748 percentage points.

The result represents an average effect across the randomized experiment. It does not establish that every treated customer benefited.

## 8. Data Coverage

All 200,039 customers in the training dataset were matched to purchase history.

| Group | Customers | With purchase history |
|---|---:|---:|
| Control | 100,058 | 100,058 |
| Treatment | 99,981 | 99,981 |

The training and test customer IDs had no overlap in the initial data inspection.

This provides complete purchase-history coverage for the training population, subject to the feature reference date and pre-treatment assumptions.

## 9. Data Quality and Feature Engineering Decisions

| Finding | Final handling |
|---|---|
| Implausible ages | Ages outside 18–100 treated as missing |
| Invalid or unavailable age | Retain `age_invalid_flag` |
| Unknown gender | Preserve as explicit `U` category |
| Right-skewed transaction values | Retain original values |
| Right-skewed customer frequency | Retain customers and original frequency |
| Extreme customer spending | Retain; no automatic customer removal |
| Unmatched product records | Preserve unmatched records as missing product attributes |
| Encoded category and store IDs | Preserve as categorical identifiers |
| Large purchase dataset | Process with PySpark |
| Future redemption dates | Exclude from pre-treatment redemption features |
| Feature reference date | Use 19 March 2019 |
| Potential post-treatment leakage | Exclude purchase and redemption information after the documented cutoff |

## 10. Conclusion

The exploratory analysis established the foundation for customer-level feature engineering and uplift modeling.

The dataset contains substantial customer purchase history, a large transaction volume, and a randomized campaign with a positive observed aggregate conversion-rate difference.

Customer behavior is heterogeneous and right-skewed, making it useful to examine multiple dimensions of purchasing activity rather than relying on a single customer profile.

The subsequent project stages transformed the purchase history into customer-level behavioral, product, store, and demographic features, analyzed the randomized experiment, and developed T-Learner and X-Learner uplift models.

For the formal treatment-effect results, model comparisons, and policy analysis, refer to the corresponding experiment, modeling, and evaluation notebooks.

---

**Notebook:** `02_exploratory_data_analysis.ipynb`  
**Report:** `reports/eda_report.md`  
**Dataset files:** Excluded from version control and intended to remain local.