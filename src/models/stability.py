"""Cross-validation and point-in-time stability utilities for the candidate model."""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.models.evaluation import calculate_binary_metrics
from src.models.lightgbm_model import ApplicationLightGBMClassifier


CV_METRICS = (
    "roc_auc",
    "pr_auc",
    "ks",
    "log_loss",
    "brier_score",
    "best_iteration",
)


def run_stratified_cross_validation(
    features: pd.DataFrame,
    target: pd.Series,
    model_params: Mapping[str, Any],
    *,
    n_splits: int = 3,
    random_state: int = 42,
    early_stopping_rounds: int = 100,
) -> pd.DataFrame:
    """Run sequential stratified folds with fold-local preprocessing and categories."""
    if len(features) != len(target) or features.empty:
        raise ValueError("Features and target must be non-empty and equal length.")
    labels = pd.Series(target).reset_index(drop=True).astype("int8")
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Cross-validation target must contain only 0 and 1.")
    frame = features.reset_index(drop=True)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_assignment = np.full(len(frame), -1, dtype="int8")
    records: list[dict[str, Any]] = []

    for fold, (train_positions, valid_positions) in enumerate(
        splitter.split(frame, labels), start=1
    ):
        if np.intersect1d(train_positions, valid_positions).size:
            raise ValueError(f"Fold {fold} has overlapping train and validation rows.")
        if (fold_assignment[valid_positions] != -1).any():
            raise ValueError("A customer row was assigned to more than one OOF fold.")
        fold_assignment[valid_positions] = fold

        x_train = frame.iloc[train_positions]
        y_train = labels.iloc[train_positions]
        x_valid = frame.iloc[valid_positions]
        y_valid = labels.iloc[valid_positions]
        model = ApplicationLightGBMClassifier(model_params=dict(model_params))
        model.fit(
            x_train,
            y_train,
            eval_set=(x_valid, y_valid),
            eval_metric="auc",
            early_stopping_rounds=early_stopping_rounds,
            log_period=200,
        )
        probability = model.predict_proba(x_valid)[:, 1]
        metrics = calculate_binary_metrics(y_valid, probability, threshold=0.5)
        records.append(
            {
                "fold": fold,
                "train_size": len(train_positions),
                "valid_size": len(valid_positions),
                "train_default_rate": float(y_train.mean()),
                "valid_default_rate": float(y_valid.mean()),
                "best_iteration": model.best_iteration_,
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "ks": metrics["ks"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "mean_predicted_probability": metrics["mean_predicted_default"],
                "actual_default_rate": metrics["actual_default_rate"],
            }
        )
        del model, x_train, y_train, x_valid, y_valid, probability
        gc.collect()

    if (fold_assignment < 1).any():
        raise ValueError("Not every customer row received exactly one OOF fold.")
    return pd.DataFrame.from_records(records)


def summarize_cross_validation(
    fold_metrics: pd.DataFrame,
    fixed_holdout_metrics: Mapping[str, Any],
) -> pd.DataFrame:
    """Summarize fold dispersion and compare it with the fixed holdout result."""
    missing = sorted(set(CV_METRICS).difference(fold_metrics.columns))
    if missing:
        raise ValueError(f"Cross-validation metrics are missing columns: {missing}.")
    records = []
    for metric in CV_METRICS:
        values = fold_metrics[metric].astype("float64")
        fixed_value = float(fixed_holdout_metrics[metric])
        mean_value = float(values.mean())
        records.append(
            {
                "metric": metric,
                "mean": mean_value,
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
                "fixed_holdout_value": fixed_value,
                "fixed_holdout_minus_cv_mean": fixed_value - mean_value,
            }
        )
    return pd.DataFrame.from_records(records)


def summarize_csv_time_fields(
    path: str | Path,
    fields: Sequence[str],
    *,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Summarize large CSV time fields in chunks without retaining raw rows."""
    summaries = {
        field: {
            "row_count": 0,
            "missing_count": 0,
            "positive_count": 0,
            "zero_count": 0,
            "minimum": np.inf,
            "maximum": -np.inf,
        }
        for field in fields
    }
    for chunk in pd.read_csv(path, usecols=list(fields), chunksize=chunksize):
        for field in fields:
            values = chunk[field]
            observed = values.dropna()
            summary = summaries[field]
            summary["row_count"] += len(values)
            summary["missing_count"] += int(values.isna().sum())
            summary["positive_count"] += int(values.gt(0).sum())
            summary["zero_count"] += int(values.eq(0).sum())
            if not observed.empty:
                summary["minimum"] = min(summary["minimum"], float(observed.min()))
                summary["maximum"] = max(summary["maximum"], float(observed.max()))
    records = []
    for field, summary in summaries.items():
        if np.isinf(summary["minimum"]):
            summary["minimum"] = np.nan
            summary["maximum"] = np.nan
        records.append({"field": field, **summary})
    return pd.DataFrame.from_records(records)


def build_feature_point_in_time_audit(
    application_features: Sequence[str],
    bureau_dictionary: pd.DataFrame,
    installments_dictionary: pd.DataFrame,
    time_evidence: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Create a feature-level availability and leakage-risk evidence table."""
    required_output = [
        "feature_group",
        "feature",
        "source_table",
        "source_time_field",
        "availability_at_application",
        "evidence",
        "leakage_risk",
        "action",
        "notes",
    ]
    rows: list[dict[str, str]] = []
    for feature in application_features:
        rows.append(
            {
                "feature_group": "application",
                "feature": feature,
                "source_table": "application_train",
                "source_time_field": "application snapshot",
                "availability_at_application": "Available at application",
                "evidence": "Predictor retained by the existing application cleaner; TARGET and SK_ID_CURR are excluded",
                "leakage_risk": "Low",
                "action": "Keep",
                "notes": "Confirm equivalent fields are populated before scoring in production",
            }
        )
    rows.extend(
        [
            {
                "feature_group": "application",
                "feature": "TARGET",
                "source_table": "application_train",
                "source_time_field": "loan outcome",
                "availability_at_application": "Not available at application",
                "evidence": "Absent from raw_model_features and model_features_after_cleaning",
                "leakage_risk": "High if included; currently excluded",
                "action": "Exclude (already enforced)",
                "notes": "Training label only",
            },
            {
                "feature_group": "application",
                "feature": "SK_ID_CURR",
                "source_table": "application_train",
                "source_time_field": "application identifier",
                "availability_at_application": "Available but not predictive business evidence",
                "evidence": "Absent from raw_model_features and model_features_after_cleaning",
                "leakage_risk": "Low leakage; high memorization risk if included",
                "action": "Exclude (already enforced)",
                "notes": "Join key only",
            },
        ]
    )

    def evidence_text(field: str) -> str:
        evidence = time_evidence.get(field, {})
        if not evidence:
            return "Static feature dictionary reviewed; no direct event-time field"
        return (
            f"raw min={evidence.get('minimum')}, max={evidence.get('maximum')}, "
            f"positive_count={int(evidence.get('positive_count', 0))}, "
            f"missing_count={int(evidence.get('missing_count', 0))}"
        )

    for row in bureau_dictionary.to_dict("records"):
        feature = str(row["feature"])
        source_field = str(row.get("source_field", ""))
        source_table = str(row.get("source_table", "bureau"))
        if "DAYS_CREDIT_ENDDATE" in source_field:
            time_field = "DAYS_CREDIT_ENDDATE"
            availability = "Planned future contract date known at application"
            risk = "Low if treated as plan, not realized outcome"
            action = "Keep with documented semantics"
            notes = "Requires source-system timestamp validation"
        elif "DAYS_CREDIT_UPDATE" in source_field:
            time_field = "DAYS_CREDIT_UPDATE"
            availability = "Available after enforcing update date <= application date"
            risk = "Low after positive-date removal"
            action = "Keep; retain <=0 filter"
            notes = "Requires source-system timestamp validation"
        elif "DAYS_ENDDATE_FACT" in source_field:
            time_field = "DAYS_ENDDATE_FACT"
            availability = "Observed closure fact at or before application"
            risk = "Low based on non-positive relative dates"
            action = "Keep"
            notes = "Requires source-system timestamp validation"
        elif "DAYS_CREDIT" in source_field:
            time_field = "DAYS_CREDIT"
            availability = "Credit opening occurred at or before application"
            risk = "Low based on non-positive relative dates"
            action = "Keep"
            notes = "Requires source-system timestamp validation"
        elif "BB_" in source_field or "bureau_balance" in source_table:
            time_field = "bureau_balance.MONTHS_BALANCE"
            availability = "Monthly status at or before application"
            risk = "Low based on non-positive relative months"
            action = "Keep"
            notes = "Requires source-system timestamp validation"
        else:
            time_field = "bureau extract snapshot"
            availability = "Requires source-system timestamp validation"
            risk = "Unconfirmed operational as-of timing; no explicit leakage found"
            action = "Keep for v1; validate production timestamp"
            notes = "Static Kaggle extract does not expose ingestion/as-of timestamp"
        evidence_field = time_field.replace("bureau_balance.", "")
        rows.append(
            {
                "feature_group": "bureau",
                "feature": feature,
                "source_table": source_table,
                "source_time_field": time_field,
                "availability_at_application": availability,
                "evidence": evidence_text(evidence_field),
                "leakage_risk": risk,
                "action": action,
                "notes": notes,
            }
        )

    for row in installments_dictionary.to_dict("records"):
        feature = str(row["feature"])
        if "_RECENT_" in feature:
            time_field = "DAYS_INSTALMENT sorted descending; DAYS_ENTRY_PAYMENT"
            evidence = (
                evidence_text("DAYS_INSTALMENT")
                + "; "
                + evidence_text("DAYS_ENTRY_PAYMENT")
                + "; source code uses descending scheduled-date order"
            )
        elif any(token in feature for token in ("LATE", "DPD", "EARLY", "PAID", "PAYMENT", "SHORTFALL", "UNPAID", "UNDERPAID")):
            time_field = "DAYS_INSTALMENT; DAYS_ENTRY_PAYMENT"
            evidence = evidence_text("DAYS_INSTALMENT") + "; " + evidence_text("DAYS_ENTRY_PAYMENT")
        else:
            time_field = "DAYS_INSTALMENT"
            evidence = evidence_text("DAYS_INSTALMENT")
        rows.append(
            {
                "feature_group": "installments",
                "feature": feature,
                "source_table": "installments_payments",
                "source_time_field": time_field,
                "availability_at_application": "Supported by non-positive relative dates; requires source-system timestamp validation",
                "evidence": evidence,
                "leakage_risk": "Low in static data; operational as-of timing unverified",
                "action": "Keep for v1; validate source extract timestamp",
                "notes": "Window definitions and feature construction do not use TARGET",
            }
        )
    return pd.DataFrame.from_records(rows, columns=required_output)


def summarize_recent_window_stability(
    installments_features: pd.DataFrame,
) -> pd.DataFrame:
    """Describe recent 3/6/12 feature coverage, tails, and full-history correlation."""
    required = {
        "INSTALLMENTS_RECORD_COUNT",
        "INSTALLMENTS_LATE_RATE",
        "INSTALLMENTS_DPD_MEAN",
        "INSTALLMENTS_DPD_MAX",
        "INSTALLMENTS_UNDERPAID_RATE",
    }
    missing = sorted(required.difference(installments_features.columns))
    if missing:
        raise ValueError(f"Installments feature table is missing: {missing}.")
    metric_map = {
        "LATE_RATE": "INSTALLMENTS_LATE_RATE",
        "DPD_MEAN": "INSTALLMENTS_DPD_MEAN",
        "DPD_MAX": "INSTALLMENTS_DPD_MAX",
        "UNDERPAID_RATE": "INSTALLMENTS_UNDERPAID_RATE",
    }
    records = []
    total = len(installments_features)
    for window in (3, 6, 12):
        full_window_count = int(
            installments_features["INSTALLMENTS_RECORD_COUNT"].ge(window).sum()
        )
        for suffix, full_feature in metric_map.items():
            feature = f"INSTALLMENTS_RECENT_{window}_{suffix}"
            if feature not in installments_features:
                raise ValueError(f"Missing recent-window feature: {feature}.")
            values = installments_features[feature]
            observed = values.dropna().astype("float64")
            q01 = float(observed.quantile(0.01))
            q99 = float(observed.quantile(0.99))
            q25 = float(observed.quantile(0.25))
            q75 = float(observed.quantile(0.75))
            iqr = q75 - q25
            lower = q25 - 3.0 * iqr
            upper = q75 + 3.0 * iqr
            extreme_count = int(((observed < lower) | (observed > upper)).sum())
            recent_twelve = installments_features[f"INSTALLMENTS_RECENT_12_{suffix}"]
            records.append(
                {
                    "window": window,
                    "feature": feature,
                    "corresponding_full_history_feature": full_feature,
                    "non_missing_customer_count": len(observed),
                    "coverage_rate": len(observed) / total,
                    "customers_with_full_window": full_window_count,
                    "full_window_coverage_rate": full_window_count / total,
                    "mean": float(observed.mean()),
                    "median": float(observed.median()),
                    "standard_deviation": float(observed.std(ddof=1)),
                    "p01": q01,
                    "p99": q99,
                    "extreme_count_3iqr": extreme_count,
                    "extreme_rate_3iqr": extreme_count / len(observed),
                    "correlation_with_full_history": float(values.corr(installments_features[full_feature])),
                    "correlation_with_recent_12": float(values.corr(recent_twelve)),
                }
            )
    return pd.DataFrame.from_records(records)
