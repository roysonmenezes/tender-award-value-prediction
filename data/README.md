# Exercise 2 student data

Use these files with the Exercise 2 assignment handout:

- `tenders_train.csv`: pre-award tender features for labeled training rows.
- `awards_train.csv`: EUR award-value targets keyed by `record_id`.
- `tenders_test.csv`: pre-award features for prediction; test labels are not included.
- `data_dictionary.md`: observation unit, field definitions, joins, and source limitations.

Join the training files one-to-one on `record_id`. The prediction output must contain exactly `record_id,predicted_value`, with one row per test record and a finite, non-negative value in EUR. Use `procedure_group_id` only to group observations during validation and check leakage; it is not a predictor. `record_id` is also an identifier, not a predictor.

The hidden test labels are instructor-only. Do not attempt to infer or retrieve them from another source.
