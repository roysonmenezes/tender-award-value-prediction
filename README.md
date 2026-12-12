# Exercise 2 submission : Kenute Menezes, Royson





## Repository layout

```
solution.py              # full pipeline: quality report, EDA, features, validation, prediction
requirements.txt         # pinned dependencies (Python 3.11)
validation_metrics.json  # model comparison on the validation split (generated)
predictions.csv          # test-set predictions (generated)
business_case.pdf        # two-page business case
business_case/           # HTML source and figure for the business case
eda/                     # exploratory tables and figures (generated)
explainer/index.html     # plain-language visual explainer of the project
app.py                   # Streamlit web UI (single prediction, CSV batch, model overview)
train_model.py           # trains the selected model once and saves it to model/
model/                   # saved model + form metadata used by app.py (generated)
```

The course-provided data (`tenders_train.csv`, `awards_train.csv`,
`tenders_test.csv` and their data dictionary) is not redistributed here, and
neither is `quality_report.json`, which is generated from it. To reproduce the
results, place the course files in a local `data/` folder and run the commands
below.

## Web app

A small Streamlit UI (`app.py`) serves the selected extra-trees model:

- **Single tender:** enter the notice details in a form and get the predicted
  award value plus a 10th-90th percentile range across the ensemble's trees.
- **Batch:** upload a CSV in the `tenders_test.csv` format and download
  predictions.
- **About the model:** validation results and the main drivers.

```bash
pip install -r requirements.txt
python train_model.py          # once: writes model/model.joblib (~54 MB) and model/metadata.json
streamlit run app.py
```

The saved model is the same refit-on-all-training-rows model as
`train_and_predict`; it reproduces `predictions.csv` exactly.

## Reproducing the solution


- Dependencies: Python 3.11.18 with the versions pinned in `requirements.txt`
  (`pip install -r requirements.txt`): numpy 2.4.6, pandas 3.1.2 and
  scikit-learn 1.9.1 are required by `train_and_predict`; matplotlib 3.11.2 and
  tabulate 0.10.0 are only needed for the optional exploratory outputs
  (`--eda-dir`). Verified in a fresh virtual environment with network access
  disabled during execution; a full run takes about 20 s on a laptop CPU.
- Random seeds: `RANDOM_STATE = 42` for all tree models (`random_state`); the
  validation split is deterministic (date order, ties broken by group id).
  Tree ensembles use `n_jobs=-1`; repeated runs agree to within ~1e-6 EUR
  (floating-point summation order).
- Instructions for regenerating quality and validation reports:
  `quality_report.json` and the exploratory tables/figures are produced by
  `solution.py` (functions `build_quality_report` and `run_eda`):

  ```bash
  python solution.py --tenders data/tenders_train.csv --awards data/awards_train.csv \
      --test data/tenders_test.csv --quality-report quality_report.json --eda-dir eda
  ```

  Validation report and predictions (also produced by `train_and_predict`,
  which runs the same validation and model selection before the final refit):

  ```bash
  python solution.py --tenders data/tenders_train.csv --awards data/awards_train.csv \
      --test data/tenders_test.csv --validation-metrics validation_metrics.json \
      --predictions predictions.csv
  ```

- Preprocessing, derived predictors, and missing-value handling: see
  "Part 2" below.
- Outlier handling: no rows are removed. Placeholder-like low awards and very
  large awards are kept (see Part 1); their influence is controlled by
  modelling on the `log1p` scale and by the `at_turnover_floor` feature.
- Validation strategy and group-separation evidence: `chronological_grouped`;
  see "Part 3" below.
- Models compared, hyperparameters, selection rationale: see "Part 3" below.

## Part 1 - data exploration and validation

All numbers below are computed by `run_eda` / `build_quality_report` on the
unmodified supplied files (pandas default missing-token parsing).

**Linkage and integrity.** `tenders_train.csv` and `awards_train.csv` both have
10,775 rows, no duplicate `record_id`, and identical `record_id` sets; the join
on `record_id` is verified one-to-one (`validate="one_to_one"`) with every
training record matched to exactly one label. `tenders_test.csv` has 5,000
rows and no duplicate IDs. Train and test share **0** `record_id` values and
**0** `procedure_group_id` values. In training, 10,135 distinct procedures
cover 10,775 rows (up to 29 rows per procedure), so grouped validation is needed.

**Missing values** (all other columns complete):

| column | train missing | train rate | test missing | test rate |
|---|---:|---:|---:|---:|
| nuts_code | 2,086 | 19.36% | 867 | 17.34% |
| tender_deadline | 114 | 1.06% | 130 | 2.60% |
| procurement_method | 1 | 0.01% | 1 | 0.02% |

`framework_types` uses the literal string `none` for "no framework"; this is a
category, not a missing value.

**Table 1 - training target `awarded_value` (EUR).**

| min | median | mean | p90 | p95 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 246,580 | 1,044,641 | 1,669,273 | 3,133,705 | 9,480,398 | 712,689,493 |

The distribution is extremely right-skewed (skew 48 raw); `log1p` makes the
main mass roughly symmetric around EUR 250k (`eda/fig1_target_distribution.png`).

**Table 2 - target value bands.**

| band (EUR) | rows | share |
|---|---:|---:|
| <= 1 | 272 | 2.52% |
| (1, 100] | 76 | 0.71% |
| (100, 1k] | 103 | 0.96% |
| (1k, 10k] | 65 | 0.60% |
| (10k, 100k] | 2,340 | 21.72% |
| (100k, 1M] | 6,152 | 57.10% |
| (1M, 10M] | 1,673 | 15.53% |
| (10M, 100M] | 86 | 0.80% |
| > 100M | 8 | 0.07% |

**Outliers.**
- *Low tail:* 272 awards are exactly EUR 1 (plus 27 at exactly EUR 100). These
  look like placeholder/unit-price reports rather than contract values. They
  are not random: all 451 awards <= EUR 1,000 have the minimum
  `minimum_annual_turnover_eur` of EUR 10,000 (475 training rows sit at that
  floor, median award EUR 1), are single-lot, and have short planned durations
  (`eda/fig2_drivers.png`). 179 test rows share this floor, so these rows are
  kept: the hidden test set likely contains the same pattern and RMSLE
  penalises them heavily.
- *High tail:* 94 awards exceed EUR 10M and 8 exceed EUR 100M (max EUR 713M,
  road/bridge and waterway works). Their features are consistent with large
  projects (5-8 lots, 700-1,100 planned days, turnover requirements
  > EUR 400M), so they are treated as genuine and kept. Modelling on the
  `log1p` scale limits their leverage instead of discarding them.
- *Dates:* the tender lead time (`tender_deadline - publication_date`) has
  median 32 days, but 24 training rows have a negative lead time (min -64 days)
  and 114 are missing; these are flagged rather than silently clipped.

**Feature signals (Spearman rho with `log1p(awarded_value)`):**
`minimum_annual_turnover_eur` 0.97, `minimum_employees` 0.88,
`planned_contract_duration_days` 0.87, ISO 27001/50001/45001 0.81/0.78/0.73,
`number_of_lots` 0.46, `two_seater_company_cars` -0.01 (no signal). These
near-perfect relations reflect the disclosed synthetic, target-conditioned
teaching features. `buyer_country` is constant (DEU); `contract_category` is
`works` for 10,772 of 10,775 rows.

Further tables (category breakdowns, top-10 awards, lead times) and figures
are written to `eda/` by `run_eda`.

## Part 2 - join, clean and engineer features

Implemented in `solution.py` (`load_training_data`, `FeatureEngineer`,
`build_preprocessor`).

**Join.** `tenders_train.csv` and `awards_train.csv` are joined on
`record_id` with `validate="one_to_one"`; the run aborts if any training record
lacks exactly one label. Code columns (`cpv_code`, `nuts_code`) are read as
strings so leading zeros are preserved. `record_id` and `procedure_group_id`
are removed from the predictors; `procedure_group_id` is kept separately for
grouped validation only.

**Excluded raw columns.** `buyer_country` (constant `DEU`);
`two_seater_company_cars` and `company_headquarters_region` (no plausible link
to contract scope and no signal: Spearman rho -0.01, regional medians within
+/-0.1 log units); raw `buyer_name`, dates and codes (replaced by the derived
features below).

**Derived predictors** (row-wise, from the supplied fields):

| feature | definition | rationale |
|---|---|---|
| `lead_time_days` | `tender_deadline - publication_date` in days | submission window; negative values kept and flagged (`lead_time_negative`), missing deadlines flagged (`deadline_missing`) |
| `pub_month` | month of `publication_date` | seasonality of tendering |
| `cpv_group` | first 3 CPV digits (e.g. 452 = civil engineering) | type of construction work |
| `cpv_specificity` | significant digits of the 8-digit CPV code | generic vs. specific scope |
| `nuts_region` | first 3 NUTS characters (federal state); `missing` level for absent codes; `nuts_missing` flag | regional price level |
| `buyer_type` | keyword rules on the buyer name: federal, state, district, city, municipality, public company, health, education, other | buyer size/role; median award ranges from EUR 0.19M (city) to EUR 0.59M (federal) |
| `iso_count` | number of required ISO certificates | overall qualification level |
| `log_turnover_per_employee`, `log_turnover_per_day`, `log_turnover_per_lot` | ratios of minimum turnover to employees, planned duration and lots | contract scale normalised by duration and lot structure |
| `is_framework` | `framework_types` contains a framework value | framework agreements behave differently |

**Data-driven features learned only from fitting rows** (in
`FeatureEngineer.fit`, applied unchanged in `transform`):
`at_turnover_floor` (minimum turnover <= smallest turnover in the fitting
data; captures the EUR 1 placeholder cluster) and `log_buyer_freq` (number of
fitting rows per buyer; unseen buyers get 0).

**Skew.** Money and size fields (`minimum_annual_turnover_eur`,
`minimum_employees`, `planned_contract_duration_days`) and their ratios enter
on a `log1p` scale. The target is modelled as `log1p(awarded_value)`, which
matches the RMSLE metric.

**Missing values and encoding** (`build_preprocessor`, a scikit-learn
`Pipeline`): numeric features use median imputation plus a missing indicator
and standard scaling; categorical features have an explicit `missing` level
and are one-hot encoded with levels seen in fewer than 20 fitting rows pooled
into an "infrequent" column. Unseen levels in validation/test data map to that
column. The result is 67 numeric columns.

**Leakage control.** Every learned component (turnover floor, buyer
frequencies, imputation medians, scaler, encoder categories) is fitted on the
fitting partition only and then applied unchanged to validation and test
data. This is verified by a test: a fitted pipeline's serialized state is
identical before and after transforming validation and test rows, the
learned turnover floor and buyer counts equal those of the fitting rows only,
and all outputs are finite. The supplied target-conditioned synthetic features
(e.g. minimum turnover, rho 0.97 with the target) are used as disclosed
teaching inputs; this is distinct from leakage introduced by the pipeline.

## Part 3 - train and evaluate regression models

Implemented in `solution.py` (`chronological_grouped_split`, `make_models`,
`evaluate_models`, `train_and_predict`).

**Validation split (`chronological_grouped`).** Each procedure
(`procedure_group_id`) is dated by its earliest tender publication date.
Procedures are sorted by that date and the latest 20% of procedures form the
validation partition: 8,679 fitting rows from procedures starting
2025-01-02 to 2025-08-01 and 2,096 validation rows from procedures starting
2025-08-01 to 2025-11-28 (a fitting procedure may contain later notices, up to
2025-09-01; ties on the cut-off date are split by group id). Whole
procedures are assigned to one side, so `procedure_group_overlap_rows` is 0;
the code computes this count and aborts if it is not zero. Validating on later
tenders mimics the real task of predicting 2026 awards from 2025 data.

**Models** (all compared on the identical 2,096 validation rows):

| model | description and hyperparameters | RMSLE | MAE (EUR) |
|---|---|---:|---:|
| `median_baseline` | median `awarded_value` of the fitting rows (EUR 249,603) for every row | 2.609 | 662,633 |
| `ridge` | Ridge regression, `alpha=1.0`, scaled features | 0.568 | 194,664 |
| `random_forest` | 300 trees, `min_samples_leaf=2`, `max_features=0.5`, seed 42 | 0.367 | 135,316 |
| **`extra_trees`** | 300 extremely randomised trees, `min_samples_leaf=2`, `max_features=0.5`, seed 42 | **0.364** | **133,041** |
| `hist_gradient_boosting` | 600 iterations, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=1.0`, seed 42 | 0.388 | 158,246 |

All supervised models use the Part 2 preprocessing pipeline, fitted inside
each model on the fitting rows only, and are trained on `log1p(awarded_value)`
with squared error, which is exactly the RMSLE objective. Predictions are
transformed back with `expm1` and clipped at 0.

**Selection.** The supervised model with the lowest validation RMSLE is
selected automatically (`extra_trees`); hidden test results are never used.
Extra trees and random forest are practically tied (difference 0.003), and
both clearly beat ridge, which cannot capture the non-linear jump between
the EUR 1 placeholder cluster and regular awards. Hyperparameters are fixed,
conventional defaults chosen before validation; no search was run on the
validation rows.

**Error analysis.** Most of the remaining error comes from the small
placeholder cluster: for extra trees the validation RMSLE is about 1.41 on
awards <= EUR 1,000 versus about 0.21 on all other awards.

**Final model.** After selection, the selected model is refitted on all
10,775 labeled training rows and predicts all 5,000 test rows (one row per
test `record_id`, finite and non-negative; checked in code). Predicted values
are rounded to 2 decimal places (EUR cents), and `predictions.csv` is written
with exactly two decimals.


## Generative AI disclosure

- Tools used: Claude Opus 5.5 

- Claude was used as a coding
  assistant to help write, debug and refactor the implementation in
  `solution.py` (data loading and join, quality report, exploratory analysis,
  feature engineering, preprocessing pipeline, grouped chronological validation,
  model comparison and final prediction), to help draft and structure the
  documentation in this `README.md`, and to help draft, structure and lay out
  the Business Case (`business_case.pdf`).
  (`quality_report.json`, `validation_metrics.json`, `predictions.csv`) were
  produced by running that code on the supplied data; no reported numbers were
  written by the AI tool directly.

- How generated suggestions were checked: All AI-assisted code was manually
  verified by proofreading it line by line and by executing it end to end on
  the supplied data. I checked that the script runs without errors, that the
  join is one-to-one, that the validation split has zero procedure-group
  overlap, that the JSON reports and `predictions.csv` have the required format,
  types and row counts, and that every number quoted in this README and in the
  Business Case matches the output of the code. I reviewed and edited the
  Business Case text so that its conclusions, limitations and recommendations
  reflect my own assessment, and checked that it is no longer than two pages.



## Final checklist

- [x] Implemented the required callable; no interaction or external services.
- [x] Replaced all JSON placeholders with calculated values of the required types.
- [x] Generated all test predictions with exact IDs and valid EUR values.
- [x] Replaced the placeholder Business Case with my completed two-page-or-shorter PDF.
- [x] Documented dependencies, reproduction instructions, seeds and AI use.
- [x] Verified isolated Python 3.11 execution.
- [x] Packaged exactly the required files at ZIP root, with no provided datasets.
