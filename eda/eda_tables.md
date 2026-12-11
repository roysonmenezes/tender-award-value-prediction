# Exercise 2 - Part 1 exploratory tables

## target_distribution

| statistic    |   awarded_value_eur |
|:-------------|--------------------:|
| count        |           1.078e+04 |
| min          |           1         |
| p1           |           1         |
| p5           |           1.143e+04 |
| p10          |           3.57e+04  |
| p25          |           9.407e+04 |
| p50          |           2.466e+05 |
| p75          |           6.572e+05 |
| p90          |           1.669e+06 |
| p95          |           3.134e+06 |
| p99          |           9.48e+06  |
| p99.9        |           5.832e+07 |
| mean         |           1.045e+06 |
| max          |           7.127e+08 |
| skew (raw)   |          48.07      |
| skew (log1p) |          -2.623     |

## value_bands

| awarded_value_band   |   rows |     share |
|:---------------------|-------:|----------:|
| <=1                  |    272 | 0.02524   |
| (1,100]              |     76 | 0.007053  |
| (100,1k]             |    103 | 0.009559  |
| (1k,10k]             |     65 | 0.006032  |
| (10k,100k]           |   2340 | 0.2172    |
| (100k,1M]            |   6152 | 0.571     |
| (1M,10M]             |   1673 | 0.1553    |
| (10M,100M]           |     86 | 0.007981  |
| >100M                |      8 | 0.0007425 |

## missingness_nonzero

| column             |   train_missing |   test_missing |   train_rate |   test_rate |
|:-------------------|----------------:|---------------:|-------------:|------------:|
| nuts_code          |            2086 |            867 |    0.1936    |      0.1734 |
| procurement_method |               1 |              1 |    9.281e-05 |      0.0002 |
| tender_deadline    |             114 |            130 |    0.01058   |      0.026  |

## spearman_with_log_target

| feature                        |   spearman_rho |
|:-------------------------------|---------------:|
| minimum_annual_turnover_eur    |        0.9694  |
| minimum_employees              |        0.8827  |
| planned_contract_duration_days |        0.8742  |
| requires_iso_27001             |        0.8066  |
| requires_iso_50001             |        0.7824  |
| requires_iso_45001             |        0.725   |
| requires_iso_14001             |        0.4926  |
| minimum_company_age_years      |        0.4695  |
| number_of_lots                 |        0.4586  |
| requires_iso_9001              |        0.3337  |
| two_seater_company_cars        |       -0.00769 |
| lead_time_days                 |       -0.03121 |

## target_by_category

| feature           | level         |   rows |   median_eur |   share_eq_1_eur |
|:------------------|:--------------|-------:|-------------:|-----------------:|
| procedure_type    | neg-w-call    |     75 |    3.425e+06 |          0.1067  |
| procedure_type    | open          |  10660 |    2.437e+05 |          0.02477 |
| procedure_type    | oth-single    |      1 |    2.072e+04 |          0       |
| procedure_type    | restricted    |     39 |    6.638e+05 |          0       |
| framework_types   | fa-mix|none   |      5 |    4         |          0       |
| framework_types   | fa-w-rc|none  |     44 |    5.178e+05 |          0       |
| framework_types   | fa-wo-rc|none |     53 |    7.866e+05 |          0.1509  |
| framework_types   | none          |  10673 |    2.438e+05 |          0.02474 |
| contract_category | services      |      3 |    1.804e+05 |          0       |
| contract_category | works         |  10772 |    2.466e+05 |          0.02525 |
| number_of_lots    | 1             |   5731 |    1.43e+05  |          0.04746 |
| number_of_lots    | 2             |   2675 |    3.38e+05  |          0       |
| number_of_lots    | 3             |   1576 |    5.546e+05 |          0       |
| number_of_lots    | 4             |    615 |    8.748e+05 |          0       |
| number_of_lots    | 5             |    155 |    1.824e+06 |          0       |
| number_of_lots    | 6             |     18 |    1.909e+06 |          0       |
| number_of_lots    | 7             |      3 |    1.775e+08 |          0       |
| number_of_lots    | 8             |      2 |    3.591e+08 |          0       |

## top10_awards

|   awarded_value |   cpv_code |   number_of_lots |   minimum_annual_turnover_eur |   minimum_employees |   planned_contract_duration_days | framework_types   |
|----------------:|-----------:|-----------------:|------------------------------:|--------------------:|---------------------------------:|:------------------|
|       7.127e+08 |   45233120 |                8 |                    5442380000 |                1667 |                             1113 | none              |
|       4.954e+08 |   45247100 |                7 |                    2416030000 |                1195 |                             1031 | none              |
|       4.596e+08 |   45210000 |                6 |                    1034460000 |                1322 |                             1010 | none              |
|       2.891e+08 |   45220000 |                5 |                    1860600000 |                1005 |                              854 | none              |
|       2.164e+08 |   45233131 |                4 |                    1450820000 |                 653 |                              832 | none              |
|       1.775e+08 |   45262311 |                7 |                     948310000 |                 852 |                              769 | none              |
|       1.183e+08 |   45422100 |                5 |                     403070000 |                 276 |                              703 | none              |
|       1.171e+08 |   45220000 |                4 |                     495410000 |                 574 |                              694 | none              |
|       9.843e+07 |   45311000 |                5 |                     359450000 |                 539 |                              643 | none              |
|       6.677e+07 |   45331000 |                5 |                     146300000 |                 164 |                              574 | none              |

## dates_and_lead_time

| check                    | value                    |
|:-------------------------|:-------------------------|
| train publication range  | 2025-01-02 .. 2025-11-28 |
| test publication range   | 2025-01-09 .. 2026-09-18 |
| lead time missing        | 114                      |
| lead time < 0 days       | 24                       |
| lead time median days    | 32.0                     |
| lead time min / max days | -64 / 90                 |
