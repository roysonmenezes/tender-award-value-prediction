"""Web UI for the tender award value model.

    streamlit run app.py

Needs model/model.joblib and model/metadata.json (create them with
``python train_model.py``). The model classes live in solution.py, which must
stay importable next to this file.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import solution  # noqa: F401  (needed to unpickle the model's classes)

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"

st.set_page_config(page_title="Tender award value predictor", page_icon="🏗️", layout="wide")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_DIR / "model.joblib")


@st.cache_data
def load_metadata() -> dict:
    return json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def load_metrics() -> dict:
    return json.loads((ROOT / "validation_metrics.json").read_text(encoding="utf-8"))


def predict_with_range(model, X: pd.DataFrame) -> pd.DataFrame:
    """Point prediction plus a 10th-90th percentile range across the ensemble's trees."""
    preprocess = model.pipeline_.named_steps["preprocess"]
    forest = model.pipeline_.named_steps["model"]
    Z = preprocess.transform(X)
    per_tree = np.stack([t.predict(Z) for t in forest.estimators_])  # log1p scale
    return pd.DataFrame(
        {
            "predicted_value": np.clip(np.expm1(per_tree.mean(axis=0)), 0, None),
            "low_p10": np.clip(np.expm1(np.percentile(per_tree, 10, axis=0)), 0, None),
            "high_p90": np.clip(np.expm1(np.percentile(per_tree, 90, axis=0)), 0, None),
        },
        index=X.index,
    )


def eur(x: float) -> str:
    if x >= 1e6:
        return f"€{x / 1e6:,.2f}M"
    if x >= 1e3:
        return f"€{x / 1e3:,.0f}k"
    return f"€{x:,.0f}"


missing = [p.name for p in (MODEL_DIR / "model.joblib", MODEL_DIR / "metadata.json") if not p.exists()]
if missing:
    st.error(f"Missing {', '.join(missing)} in `model/`. Run `python train_model.py` first.")
    st.stop()

model = load_model()
meta = load_metadata()
opts = meta["options"]
med = meta["medians"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏗️ Tender award value predictor")
st.caption(
    "Estimates the awarded contract value (EUR) of a German public construction tender "
    f"(CPV division 45) from its pre-award notice. Model: extra trees, trained on "
    f"{meta['training_rows']:,} awards published in 2025."
)

tab_single, tab_batch, tab_model = st.tabs(["Single tender", "Batch (CSV upload)", "About the model"])

# ---------------------------------------------------------------------------
# Single prediction
# ---------------------------------------------------------------------------
with tab_single:
    with st.form("tender"):
        st.subheader("Company requirements and scope")
        c1, c2, c3 = st.columns(3)
        turnover = c1.number_input(
            "Minimum annual turnover (EUR)", min_value=0, value=int(med["minimum_annual_turnover_eur"]),
            step=50_000, help="The strongest single driver of the predicted value.",
        )
        employees = c2.number_input("Minimum employees", min_value=1, value=int(med["minimum_employees"]))
        company_age = c3.number_input("Minimum company age (years)", min_value=0, value=int(med["minimum_company_age_years"]))
        duration = c1.number_input(
            "Planned contract duration (days)", min_value=1, value=int(med["planned_contract_duration_days"])
        )
        lots = c2.number_input("Number of lots", min_value=1, max_value=50, value=int(med["number_of_lots"]))
        isos = c3.multiselect(
            "Required ISO certificates", ["9001", "14001", "45001", "50001", "27001"], default=["9001", "14001"]
        )

        st.subheader("Notice details")
        c1, c2, c3 = st.columns(3)
        pub_date = c1.date_input("Publication date", value=dt.date(2026, 3, 2))
        deadline = c2.date_input("Submission deadline", value=dt.date(2026, 4, 2))
        cpv_code = c3.text_input("CPV code", value="45233120", help="8-digit code starting with 45, e.g. 45233120 = road construction.")
        buyer_name = c1.text_input("Buyer (contracting authority)", value="Stadt Musterstadt",
                                   help="Used to infer the buyer type (federal, state, city, …).")
        nuts_region = c2.selectbox("Region (NUTS-1)", ["unknown", *opts["nuts_region"]],
                                   help="DE1 = Baden-Württemberg, DE2 = Bavaria, DEA = North Rhine-Westphalia, …")
        framework = c3.selectbox("Framework agreement", opts["framework_types"])
        procurement_method = c1.selectbox("Procurement method", opts["procurement_method"])
        procedure_type = c2.selectbox("Procedure type", opts["procedure_type"])
        contract_category = c3.selectbox("Contract category", opts["contract_category"])

        submitted = st.form_submit_button("Predict award value", type="primary")

    if submitted:
        if not cpv_code.strip().isdigit():
            st.error("CPV code must contain digits only, e.g. 45233120.")
        else:
            row = pd.DataFrame([{
                "publication_date": pub_date.isoformat(),
                "cpv_code": cpv_code.strip(),
                "nuts_code": None if nuts_region == "unknown" else nuts_region,
                "procurement_method": procurement_method,
                "procedure_type": procedure_type,
                "contract_category": contract_category,
                "buyer_name": buyer_name.strip() or None,
                "buyer_country": "DEU",
                "tender_deadline": deadline.isoformat(),
                "framework_types": framework,
                "number_of_lots": lots,
                "minimum_employees": employees,
                "minimum_annual_turnover_eur": turnover,
                "minimum_company_age_years": company_age,
                **{f"requires_iso_{k}": int(k in isos) for k in ["9001", "14001", "45001", "50001", "27001"]},
                "planned_contract_duration_days": duration,
                "company_headquarters_region": "DE-BY",
                "two_seater_company_cars": 0,
            }])
            res = predict_with_range(model, row).iloc[0]
            m1, m2 = st.columns([1, 2])
            m1.metric("Predicted award value", eur(res["predicted_value"]))
            m2.metric("Typical range (10th–90th percentile of the trees)",
                      f"{eur(res['low_p10'])} – {eur(res['high_p90'])}")
            if deadline < pub_date:
                st.warning("The deadline is before the publication date. The model accepts this (it occurs in the data) but flags it.")
            if turnover <= 10_000:
                st.info(
                    "A minimum turnover at the EUR 10,000 floor matches the cluster of placeholder awards "
                    "(often reported as EUR 1), so predictions here are very low and uncertain."
                )

# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------
with tab_batch:
    st.write(
        "Upload a CSV with the same columns as `tenders_test.csv` (one row per tender lot). "
        "You get back `record_id`, `predicted_value` and the 10th–90th percentile range."
    )
    upload = st.file_uploader("Tender CSV", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload, dtype={"cpv_code": "string", "nuts_code": "string",
                                            "record_id": "string", "procedure_group_id": "string"})
            required = [c for c in solution.ISO_COLS + [
                "publication_date", "cpv_code", "nuts_code", "procurement_method", "procedure_type",
                "contract_category", "buyer_name", "tender_deadline", "framework_types", "number_of_lots",
                "minimum_employees", "minimum_annual_turnover_eur", "minimum_company_age_years",
                "planned_contract_duration_days"] if c not in df.columns]
            if required:
                st.error("Missing columns: " + ", ".join(required))
            else:
                with st.spinner(f"Predicting {len(df):,} rows…"):
                    res = predict_with_range(model, df.drop(columns=["record_id", "procedure_group_id"], errors="ignore"))
                ids = df["record_id"] if "record_id" in df.columns else pd.Series(range(1, len(df) + 1), name="record_id")
                out = pd.concat([ids.rename("record_id").reset_index(drop=True), res.round(2).reset_index(drop=True)], axis=1)
                s1, s2, s3 = st.columns(3)
                s1.metric("Rows", f"{len(out):,}")
                s2.metric("Median prediction", eur(out["predicted_value"].median()))
                s3.metric("Total predicted value", eur(out["predicted_value"].sum()))
                st.dataframe(out, width="stretch", hide_index=True,
                             column_config={c: st.column_config.NumberColumn(format="euro")
                                            for c in ["predicted_value", "low_p10", "high_p90"]})
                st.download_button("Download predictions.csv", out.to_csv(index=False, float_format="%.2f"),
                                   file_name="predictions.csv", mime="text/csv")
        except Exception as exc:  # show a readable error instead of a stack trace
            st.error(f"Could not process the file: {exc}")

# ---------------------------------------------------------------------------
# About the model
# ---------------------------------------------------------------------------
with tab_model:
    metrics = load_metrics()
    v = metrics["validation"]
    st.write(
        f"Models were compared on a **chronological, grouped** split: the latest 20% of procedures "
        f"({v['validation_rows']:,} rows) were held out, trained on the earlier {v['fit_rows']:,} rows, "
        f"with no procedure on both sides. Lower RMSLE is better; it measures error on a log scale, "
        f"so 0.36 means a typical prediction is within about ×1.4 of the actual award."
    )
    names = {
        "median_baseline": "Median baseline", "ridge": "Ridge regression", "random_forest": "Random forest",
        "extra_trees": "Extra trees", "hist_gradient_boosting": "Gradient boosting",
    }
    mdf = pd.DataFrame([
        {"model": names.get(k, k), "RMSLE": round(s["rmsle"], 3), "MAE (EUR)": round(s["mae"]),
         "selected": "selected" if k == metrics["selected_model"] else "candidate"}
        for k, s in metrics["models"].items()
    ]).sort_values("RMSLE")

    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        base = alt.Chart(mdf).encode(
            y=alt.Y("model:N", sort=mdf["model"].tolist(), title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("RMSLE:Q", title="Validation RMSLE (lower is better)",
                    axis=alt.Axis(grid=True, gridOpacity=0.3, tickCount=5)),
        )
        bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
            color=alt.Color("selected:N", scale=alt.Scale(domain=["selected", "candidate"],
                                                          range=["#257de0", "#a8a8a8"]), legend=None),
            tooltip=["model", "RMSLE", alt.Tooltip("MAE (EUR):Q", format=",.0f"), "selected"],
        )
        labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("RMSLE:Q", format=".3f"))
        st.altair_chart((bars + labels).properties(height=230), width="stretch")
        st.caption("Blue = selected model (extra trees). Hover a bar for details.")
    with table_col:
        st.dataframe(mdf.drop(columns="selected"), hide_index=True, width="stretch",
                     column_config={"MAE (EUR)": st.column_config.NumberColumn(format="euro")})

    st.subheader("What drives the prediction")
    st.write(
        "The minimum annual turnover requirement is by far the strongest signal (Spearman ρ 0.97 with the "
        "log award), followed by minimum employees (0.88) and planned duration (0.87). Awards at the "
        "EUR 10,000 turnover floor are mostly EUR 1 placeholder reports, which cause most of the remaining error."
    )
    for fig, cap in [
        ("eda/fig2_drivers.png", "Minimum turnover and planned duration vs. awarded value (log scale)."),
        ("business_case/fig_pred_vs_actual.png", "Predicted vs. actual award on the validation split."),
        ("eda/fig1_target_distribution.png", "Distribution of awarded values: raw and log scale."),
    ]:
        if (ROOT / fig).exists():
            st.image(str(ROOT / fig), caption=cap)

    st.caption("Source code: solution.py (pipeline) · train_model.py (saves the model) · app.py (this UI).")
