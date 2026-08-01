"""Target-independent risk segmentation for saved validation predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_PREDICTION_COLUMNS = {
    "SK_ID_CURR",
    "TARGET",
    "PRED_DEFAULT",
    "DATA_SPLIT",
}
GRADE_MAP = {1: "A", 2: "A", 3: "B", 4: "B", 5: "C", 6: "C", 7: "D", 8: "D", 9: "E", 10: "E"}
GRADE_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}


def safe_divide(numerator: float | int, denominator: float | int) -> float:
    """Return a finite scalar ratio or NaN when its denominator is zero."""
    if denominator == 0 or pd.isna(denominator):
        return float("nan")
    result = float(numerator) / float(denominator)
    return result if np.isfinite(result) else float("nan")


def validate_prediction_data(
    predictions: pd.DataFrame,
    *,
    expected_rows: int = 61_503,
) -> dict[str, Any]:
    """Validate the frozen validation-prediction input and return diagnostics."""
    missing = sorted(REQUIRED_PREDICTION_COLUMNS.difference(predictions.columns))
    if missing:
        raise ValueError(f"Prediction input is missing columns: {missing}.")
    if len(predictions) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows:,} validation rows; found {len(predictions):,}."
        )
    if predictions["SK_ID_CURR"].isna().any():
        raise ValueError("SK_ID_CURR contains missing values.")
    if predictions["SK_ID_CURR"].duplicated().any():
        raise ValueError("SK_ID_CURR must be unique in validation predictions.")
    if predictions["TARGET"].isna().any():
        raise ValueError("TARGET contains missing values.")
    unexpected_target = set(predictions["TARGET"].unique()).difference({0, 1})
    if unexpected_target:
        raise ValueError(f"TARGET contains values outside 0/1: {unexpected_target}.")
    if predictions["PRED_DEFAULT"].isna().any():
        raise ValueError("PRED_DEFAULT contains missing values.")
    if not predictions["PRED_DEFAULT"].between(0.0, 1.0, inclusive="both").all():
        raise ValueError("PRED_DEFAULT must lie between 0 and 1.")
    if set(predictions["DATA_SPLIT"].unique()) != {"valid"}:
        raise ValueError("DATA_SPLIT must contain only 'valid'.")
    return {
        "row_count": len(predictions),
        "unique_customer_count": int(predictions["SK_ID_CURR"].nunique()),
        "bad_count": int(predictions["TARGET"].sum()),
        "good_count": int(predictions["TARGET"].eq(0).sum()),
        "portfolio_bad_rate": float(predictions["TARGET"].mean()),
        "unique_score_count": int(predictions["PRED_DEFAULT"].nunique()),
        "tied_score_row_count": int(
            predictions["PRED_DEFAULT"].duplicated(keep=False).sum()
        ),
    }


def assign_risk_segments(predictions: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic equal-frequency deciles and fixed A-E grades."""
    validate_prediction_data(predictions)
    # Low score means low predicted default risk. TARGET is never used in boundaries.
    ranked = predictions.sort_values(
        ["PRED_DEFAULT", "SK_ID_CURR"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    customer_count = len(ranked)
    ranked["risk_order"] = np.minimum(
        (np.arange(customer_count, dtype="int64") * 10 // customer_count) + 1,
        10,
    ).astype("int8")
    ranked["risk_decile"] = "D" + ranked["risk_order"].astype(str)
    ranked["risk_grade"] = ranked["risk_order"].map(GRADE_MAP)
    ranked["grade_order"] = ranked["risk_grade"].map(GRADE_ORDER).astype("int8")
    if ranked["risk_decile"].isna().any() or ranked["risk_grade"].isna().any():
        raise ValueError("One or more customers were not assigned a risk segment.")
    if ranked["SK_ID_CURR"].duplicated().any() or len(ranked) != len(predictions):
        raise ValueError("Risk segmentation lost or duplicated customers.")
    return ranked


def _summarize_groups(
    segmented: pd.DataFrame,
    *,
    group_field: str,
    order_field: str,
) -> pd.DataFrame:
    total_customers = len(segmented)
    total_bad = int(segmented["TARGET"].sum())
    portfolio_bad_rate = float(segmented["TARGET"].mean())
    summary = (
        segmented.groupby([group_field, order_field], observed=True, sort=True)
        .agg(
            customer_count=("SK_ID_CURR", "size"),
            predicted_score_min=("PRED_DEFAULT", "min"),
            predicted_score_max=("PRED_DEFAULT", "max"),
            mean_predicted_score=("PRED_DEFAULT", "mean"),
            actual_bad_count=("TARGET", "sum"),
        )
        .reset_index()
        .sort_values(order_field, ignore_index=True)
    )
    summary["actual_bad_count"] = summary["actual_bad_count"].astype("int64")
    summary["actual_good_count"] = summary["customer_count"] - summary["actual_bad_count"]
    summary["customer_share"] = summary["customer_count"] / total_customers
    summary["actual_bad_rate"] = summary["actual_bad_count"] / summary["customer_count"]
    summary["bad_customer_share"] = summary["actual_bad_count"] / total_bad
    high_to_low_bad = summary.sort_values(order_field, ascending=False)["actual_bad_count"].cumsum() / total_bad
    high_to_low_customer = summary.sort_values(order_field, ascending=False)["customer_count"].cumsum() / total_customers
    summary["cumulative_bad_capture_rate"] = summary[order_field].map(
        dict(zip(summary.sort_values(order_field, ascending=False)[order_field], high_to_low_bad))
    )
    summary["cumulative_customer_share"] = summary[order_field].map(
        dict(zip(summary.sort_values(order_field, ascending=False)[order_field], high_to_low_customer))
    )
    summary["lift_vs_portfolio"] = summary["actual_bad_rate"] / portfolio_bad_rate
    summary["odds_good_to_bad"] = [
        safe_divide(good, bad)
        for good, bad in zip(summary["actual_good_count"], summary["actual_bad_count"])
    ]
    return summary


def summarize_risk_deciles(segmented: pd.DataFrame) -> pd.DataFrame:
    """Summarize D1-low to D10-high risk segmentation performance."""
    summary = _summarize_groups(
        segmented,
        group_field="risk_decile",
        order_field="risk_order",
    )
    columns = [
        "risk_decile", "risk_order", "customer_count", "customer_share",
        "predicted_score_min", "predicted_score_max", "mean_predicted_score",
        "actual_bad_count", "actual_good_count", "actual_bad_rate",
        "bad_customer_share", "cumulative_bad_capture_rate",
        "cumulative_customer_share", "lift_vs_portfolio", "odds_good_to_bad",
    ]
    return summary.loc[:, columns]


def summarize_risk_grades(segmented: pd.DataFrame) -> pd.DataFrame:
    """Summarize fixed A-E grades formed from adjacent risk-decile pairs."""
    summary = _summarize_groups(
        segmented,
        group_field="risk_grade",
        order_field="grade_order",
    )
    included = (
        segmented.groupby("risk_grade", observed=True)["risk_decile"]
        .apply(lambda values: "–".join(sorted(values.unique(), key=lambda x: int(x[1:]))))
        .to_dict()
    )
    summary.insert(2, "included_deciles", summary["risk_grade"].map(included))
    columns = [
        "risk_grade", "grade_order", "included_deciles", "customer_count",
        "customer_share", "predicted_score_min", "predicted_score_max",
        "mean_predicted_score", "actual_bad_count", "actual_good_count",
        "actual_bad_rate", "bad_customer_share", "cumulative_bad_capture_rate",
        "lift_vs_portfolio", "odds_good_to_bad",
    ]
    return summary.loc[:, columns]
