"""Train the selected model once and save it for the web app (app.py).

    python train_model.py --tenders data/tenders_train.csv --awards data/awards_train.csv

Writes model/model.joblib (the fitted extra-trees pipeline, refitted on all
labeled training rows, exactly as in solution.train_and_predict) and
model/metadata.json (dropdown options and typical input values for the form).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import solution


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tenders", default="data/tenders_train.csv")
    p.add_argument("--awards", default="data/awards_train.csv")
    p.add_argument("--out-dir", default="model")
    a = p.parse_args()

    X, y, _ = solution.load_training_data(a.tenders, a.awards)
    model = solution.make_models()["extra_trees"]
    model.fit(X, y)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=("xz", 3))

    def levels(col: str) -> list[str]:
        return X[col].dropna().astype(str).value_counts().index.tolist()

    metadata = {
        "model": "extra_trees",
        "training_rows": int(len(X)),
        "sklearn_version": __import__("sklearn").__version__,
        "options": {
            "procurement_method": levels("procurement_method"),
            "procedure_type": levels("procedure_type"),
            "contract_category": levels("contract_category"),
            "framework_types": levels("framework_types"),
            "cpv_group": sorted(X["cpv_code"].dropna().str[:3].unique().tolist()),
            "nuts_region": sorted(X["nuts_code"].dropna().str[:3].unique().tolist()),
        },
        "medians": {
            c: float(pd.to_numeric(X[c]).median())
            for c in [
                "number_of_lots", "minimum_employees", "minimum_annual_turnover_eur",
                "minimum_company_age_years", "planned_contract_duration_days",
            ]
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    size_mb = (out / "model.joblib").stat().st_size / 1e6
    print(f"wrote {out / 'model.joblib'} ({size_mb:.1f} MB) and {out / 'metadata.json'}")


if __name__ == "__main__":
    main()
