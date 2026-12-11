# Exercise 2 data dictionary

Extraction date: 2026-11-08. Source: read-only projected export from `procurdat.ted`, MongoDB Developer connection.

## Observation and keys

Each row represents one positive, EUR-denominated award object linked to one pre-award tender lot in CPV division 45 (construction works). Multiple awards for one procedure or lot remain separate observations. `record_id` is the join key between tender features and training/hidden labels. `procedure_group_id` is a deterministic one-way hash used only to detect grouping and leakage; it is not a predictor. Raw TED procedure, notice, award, supplier, and winner identifiers are not distributed.

The train period is award-publication year 2025; the test period is award-publication year 2026. A feature row is taken from the latest matching tender notice published strictly before the award notice. The award notice is joined by `procedureId`, and its single `relatedLots` value must match the tender item's `relatedLot`. Tender-notice revisions are reduced to the earliest version within each notice identity before selecting the latest eligible pre-award tender notice in the procedure. Notice revisions are not treated as independent training rows.

## Files and columns

| Column | Type | Meaning and use |
|---|---|---|
| `record_id` | string | Stable opaque identifier for one award-object/tender-lot observation; join key only, never a predictor. |
| `procedure_group_id` | string | Opaque hash of the procedure identifier; use for grouped validation and overlap checks only, never as a predictor. |
| `publication_date` | ISO date string | Publication date of the selected pre-award tender notice, `YYYY-MM-DD`; available by the prediction point. |
| `cpv_code` | nullable string | Sorted, `|`-joined CPV classification code(s) attached to the matched lot's tender items. Keep leading zeros. |
| `nuts_code` | nullable string | Sorted, `|`-joined lot performance NUTS code(s), falling back to item delivery-region codes when lot-level NUTS is absent. |
| `procurement_method` | nullable string | TED/OCDS `tender.procurementMethod` as captured in the pre-award notice. |
| `procedure_type` | nullable string | `tender.process.procedureCode` as captured in the pre-award notice. |
| `contract_category` | nullable string | `tender.mainProcurementCategory` (for example, goods/services/works when supplied). |
| `buyer_name` | nullable string | Contracting authority name from the selected tender notice; an unnormalized high-cardinality category. |
| `buyer_country` | nullable string | Contracting authority country name/code from the selected tender notice. |
| `tender_deadline` | nullable ISO date string | Submission deadline from the selected pre-award tender notice, reduced to `YYYY-MM-DD`; derive lead-time features only after parsing dates. |
| `framework_types` | nullable string | Sorted, `|`-joined framework-system type values from the tender notice, when present. |
| `number_of_lots` | integer | Number of lots associated with the procurement scenario. |
| `minimum_employees` | integer | Minimum employee threshold for the participating company. |
| `minimum_annual_turnover_eur` | positive integer EUR | Minimum annual company turnover requirement. |
| `minimum_company_age_years` | integer | Minimum number of years the company must have existed. |
| `requires_iso_9001` | binary integer | Whether ISO 9001 certification is required (0/1). |
| `requires_iso_14001` | binary integer | Whether ISO 14001 certification is required (0/1). |
| `requires_iso_45001` | binary integer | Whether ISO 45001 certification is required (0/1). |
| `requires_iso_50001` | binary integer | Whether ISO 50001 certification is required (0/1). |
| `requires_iso_27001` | binary integer | Whether ISO 27001 certification is required (0/1). |
| `planned_contract_duration_days` | integer days | Planned duration of the contract. |
| `company_headquarters_region` | string | Region code for the company headquarters. |
| `two_seater_company_cars` | integer | Number of two-seater company cars. |
| `awarded_value` | positive numeric EUR | **Target only**, held in `awards_train.csv` and instructor-only `test_ground_truth.csv`; not included in the test feature file. |
| `predicted_value` | finite non-negative numeric EUR | Required student prediction output field; not present in the supplied datasets. |

`tenders_train.csv` and `tenders_test.csv` contain all feature columns above except `awarded_value` and `predicted_value`. `awards_train.csv` and `test_ground_truth.csv` contain exactly `record_id,awarded_value`. Test labels are instructor-only. Every selected CPV code begins with `45`; the CPV group is restricted to construction works for comparability.

## Missing values and source limitations

Empty MongoDB fields are emitted as empty CSV cells and read as missing values. No estimated contract value is included: the source query found no positive `tender.value.amount` entries in the 2025/2026 TED release population. Notice titles/descriptions exist in the source schema but are excluded from this version to keep the baseline feature pipeline conventional and avoid multilingual free-text preprocessing. Useful derived predictors include CPV group (first three CPV digits), publication year/month, and tender lead time in days (`tender_deadline - publication_date`); inspect negative or extreme lead times rather than silently clipping them.

The target is the reported positive award-object amount in EUR, not audited expenditure or final payments. EUR-only observations avoid currency conversion assumptions. Framework agreements, multiple-award arrangements, and unusually large values are not silently removed; `framework_types` is provided where the source exposes it, and outliers remain for students to inspect. The source has inconsistent/nullable fields, amendments and revisions, imperfect procedure linkage, and variable lot structure.

Instructor-side filtering removes records without a procedure ID, records without a unique award-to-lot association, non-EUR/nonpositive/nonfinite award values, explicitly non-active award status, award notices with no matching earlier tender lot, and duplicate notice revisions. These decisions are documented in the validation report. No name or identifier for the winning supplier, bidder count, award publication date, award notice features, or post-award field is included in the student predictors.
