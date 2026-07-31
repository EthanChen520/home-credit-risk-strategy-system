"""Business-focused Installments payment-behaviour customer features."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


INSTALLMENT_KEY = [
    "SK_ID_PREV",
    "NUM_INSTALMENT_NUMBER",
    "NUM_INSTALMENT_VERSION",
]
REQUIRED_COLUMNS = [
    "SK_ID_PREV",
    "SK_ID_CURR",
    "NUM_INSTALMENT_VERSION",
    "NUM_INSTALMENT_NUMBER",
    "DAYS_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT",
    "AMT_PAYMENT",
]
RECENT_WINDOWS = (3, 6, 12)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide safely, representing zero denominators and infinities as missing."""
    result = numerator.astype("float64").div(
        denominator.astype("float64").replace(0.0, np.nan)
    )
    return result.replace([np.inf, -np.inf], np.nan)


def read_installments(path: str | Path) -> pd.DataFrame:
    """Read only the required Installments fields with memory-conscious dtypes."""
    data = pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        dtype={
            "SK_ID_PREV": "int32",
            "SK_ID_CURR": "int32",
            "NUM_INSTALMENT_VERSION": "float32",
            "NUM_INSTALMENT_NUMBER": "int16",
            "DAYS_INSTALMENT": "float32",
            "DAYS_ENTRY_PAYMENT": "float32",
            "AMT_INSTALMENT": "float64",
            "AMT_PAYMENT": "float64",
        },
    )
    missing = sorted(set(REQUIRED_COLUMNS).difference(data.columns))
    if missing:
        raise ValueError(f"installments_payments is missing columns: {missing}.")
    return data


def _collapse_duplicate_installments(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Collapse split payments to one scheduled-installment event per exact key."""
    duplicate_mask = data.duplicated(INSTALLMENT_KEY, keep=False)
    duplicate_rows = data.loc[duplicate_mask].copy()
    duplicate_key_count = int(
        duplicate_rows.loc[:, INSTALLMENT_KEY].drop_duplicates().shape[0]
    )
    inconsistent_customer_keys = 0
    inconsistent_due_date_keys = 0

    if duplicate_key_count:
        grouped = duplicate_rows.groupby(INSTALLMENT_KEY, sort=False, dropna=False)
        inconsistent_customer_keys = int(
            grouped["SK_ID_CURR"].nunique(dropna=False).gt(1).sum()
        )
        inconsistent_due_date_keys = int(
            grouped["DAYS_INSTALMENT"].nunique(dropna=False).gt(1).sum()
        )
        if inconsistent_customer_keys:
            raise ValueError(
                f"{inconsistent_customer_keys} duplicate installment keys map to "
                "multiple SK_ID_CURR values."
            )

        collapsed = grouped.agg(
            SK_ID_CURR=("SK_ID_CURR", "first"),
            DAYS_INSTALMENT=("DAYS_INSTALMENT", "max"),
            DAYS_ENTRY_PAYMENT=("DAYS_ENTRY_PAYMENT", "max"),
            AMT_INSTALMENT=("AMT_INSTALMENT", "max"),
        )
        collapsed["AMT_PAYMENT"] = grouped["AMT_PAYMENT"].sum(min_count=1)
        collapsed = collapsed.reset_index()
        events = pd.concat(
            [data.loc[~duplicate_mask], collapsed],
            axis=0,
            ignore_index=True,
        )
    else:
        events = data.copy()

    if events.duplicated(INSTALLMENT_KEY).any():
        raise ValueError("Installment-event keys remain duplicated after aggregation.")
    diagnostics = {
        "duplicate_installment_row_count": int(duplicate_mask.sum()),
        "duplicate_installment_key_count": duplicate_key_count,
        "duplicate_key_inconsistent_customer_count": inconsistent_customer_keys,
        "duplicate_key_inconsistent_due_date_count": inconsistent_due_date_keys,
        "scheduled_installment_event_count": len(events),
    }
    return events, diagnostics


def build_installments_customer_features(
    installments: pd.DataFrame,
    application_ids: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate repayment history to one interpretable row per applicant."""
    missing = sorted(set(REQUIRED_COLUMNS).difference(installments.columns))
    if missing:
        raise ValueError(f"installments_payments is missing columns: {missing}.")
    if installments.empty:
        raise ValueError("installments_payments contains no rows.")
    if installments["SK_ID_CURR"].isna().any():
        raise ValueError("SK_ID_CURR contains missing values in installments_payments.")

    raw_positive_due_count = int(installments["DAYS_INSTALMENT"].gt(0).sum())
    raw_positive_payment_count = int(
        installments["DAYS_ENTRY_PAYMENT"].gt(0).sum()
    )
    if raw_positive_due_count or raw_positive_payment_count:
        raise ValueError(
            "Installments contains post-application dates: "
            f"DAYS_INSTALMENT={raw_positive_due_count}, "
            f"DAYS_ENTRY_PAYMENT={raw_positive_payment_count}."
        )

    raw_diagnostics: dict[str, Any] = {
        "raw_row_count": len(installments),
        "raw_column_count": installments.shape[1],
        "raw_customer_count": int(installments["SK_ID_CURR"].nunique()),
        "raw_previous_loan_count": int(installments["SK_ID_PREV"].nunique()),
        "raw_missing_customer_count": int(installments["SK_ID_CURR"].isna().sum()),
        "raw_positive_days_instalment_count": raw_positive_due_count,
        "raw_positive_days_entry_payment_count": raw_positive_payment_count,
        "raw_zero_installment_amount_count": int(
            installments["AMT_INSTALMENT"].eq(0).sum()
        ),
        "raw_missing_payment_amount_count": int(
            installments["AMT_PAYMENT"].isna().sum()
        ),
        "raw_zero_payment_amount_count": int(installments["AMT_PAYMENT"].eq(0).sum()),
    }
    events, duplicate_diagnostics = _collapse_duplicate_installments(installments)
    raw_diagnostics.update(duplicate_diagnostics)

    events["PAYMENT_DELAY"] = (
        events["DAYS_ENTRY_PAYMENT"] - events["DAYS_INSTALMENT"]
    )
    events["DAYS_PAST_DUE"] = events["PAYMENT_DELAY"].clip(lower=0)
    events["DAYS_BEFORE_DUE"] = (-events["PAYMENT_DELAY"]).clip(lower=0)
    events["PAYMENT_RATIO"] = safe_divide(
        events["AMT_PAYMENT"], events["AMT_INSTALMENT"]
    )
    events["PAYMENT_SHORTFALL"] = (
        events["AMT_INSTALMENT"] - events["AMT_PAYMENT"]
    ).clip(lower=0)
    events["SHORTFALL_RATIO"] = safe_divide(
        events["PAYMENT_SHORTFALL"], events["AMT_INSTALMENT"]
    )

    observed_timing = events["PAYMENT_DELAY"].notna()
    for feature, condition in {
        "IS_LATE": events["PAYMENT_DELAY"].gt(0),
        "IS_7DPD": events["DAYS_PAST_DUE"].ge(7),
        "IS_30DPD": events["DAYS_PAST_DUE"].ge(30),
        "IS_60DPD": events["DAYS_PAST_DUE"].ge(60),
        "IS_90DPD": events["DAYS_PAST_DUE"].ge(90),
    }.items():
        events[feature] = condition.astype("float32").where(observed_timing)
    events["IS_EARLY"] = (
        events["PAYMENT_DELAY"].lt(0).astype("float32").where(observed_timing)
    )
    events["IS_UNDERPAID"] = (
        events["AMT_PAYMENT"]
        .lt(events["AMT_INSTALMENT"])
        .astype("float32")
        .where(events["AMT_PAYMENT"].notna())
    )
    events["IS_UNPAID"] = (
        events["AMT_PAYMENT"].isna() | events["AMT_PAYMENT"].eq(0)
    ).astype("int8")

    grouped = events.groupby("SK_ID_CURR", sort=False)
    result = pd.DataFrame(index=grouped.size().index)
    dictionary_rows: list[dict[str, str]] = []

    def add(
        feature: str,
        values: pd.Series,
        *,
        source_field: str,
        calculation: str,
        aggregation_window: str,
        business_meaning: str,
        missing_treatment: str,
        point_in_time_note: str = "Uses repayment events due at or before application",
    ) -> None:
        result[feature] = values
        dictionary_rows.append(
            {
                "feature": feature,
                "source_table": "installments_payments",
                "source_field": source_field,
                "calculation": calculation,
                "aggregation_window": aggregation_window,
                "business_meaning": business_meaning,
                "missing_value_treatment": missing_treatment,
                "point_in_time_note": point_in_time_note,
            }
        )

    add(
        "INSTALLMENTS_RECORD_COUNT",
        grouped.size(),
        source_field="scheduled installment key",
        calculation="count after combining duplicate-key split payments",
        aggregation_window="all observed history",
        business_meaning="Number of scheduled repayment events",
        missing_treatment="Fill 0 for applicants without Installments history",
    )
    add(
        "INSTALLMENTS_LOAN_COUNT",
        grouped["SK_ID_PREV"].nunique(),
        source_field="SK_ID_PREV",
        calculation="nunique",
        aggregation_window="all observed history",
        business_meaning="Number of historical loans with repayment records",
        missing_treatment="Fill 0 for applicants without Installments history",
    )
    add(
        "INSTALLMENTS_AVG_RECORDS_PER_LOAN",
        safe_divide(result["INSTALLMENTS_RECORD_COUNT"], result["INSTALLMENTS_LOAN_COUNT"]),
        source_field="scheduled installment key / SK_ID_PREV",
        calculation="record count / loan count",
        aggregation_window="all observed history",
        business_meaning="Average observed installments per historical loan",
        missing_treatment="Retain NaN for a zero denominator or absent history",
    )
    for feature, aggregation, meaning in [
        ("INSTALLMENTS_DAYS_DUE_OLDEST", "min", "Oldest observed scheduled due date"),
        ("INSTALLMENTS_DAYS_DUE_RECENT", "max", "Most recent observed scheduled due date"),
    ]:
        add(
            feature,
            getattr(grouped["DAYS_INSTALMENT"], aggregation)(),
            source_field="DAYS_INSTALMENT",
            calculation=aggregation,
            aggregation_window="all observed history",
            business_meaning=meaning,
            missing_treatment="Retain NaN when history is absent",
        )
    add(
        "INSTALLMENTS_HISTORY_SPAN_DAYS",
        grouped["DAYS_INSTALMENT"].max() - grouped["DAYS_INSTALMENT"].min(),
        source_field="DAYS_INSTALMENT",
        calculation="max - min",
        aggregation_window="all observed history",
        business_meaning="Calendar span of observed repayment history",
        missing_treatment="Retain NaN when history is absent",
    )

    for label in ("LATE", "7DPD", "30DPD", "60DPD", "90DPD"):
        field = f"IS_{label}"
        add(
            f"INSTALLMENTS_{label}_COUNT",
            grouped[field].sum(),
            source_field=field,
            calculation="sum",
            aggregation_window="all observed history",
            business_meaning=f"Count of observed {label} repayment events",
            missing_treatment="Count is 0 when no qualifying observed event exists",
        )
        add(
            f"INSTALLMENTS_{label}_RATE",
            grouped[field].mean(),
            source_field=field,
            calculation="mean over events with observable payment timing",
            aggregation_window="all observed history",
            business_meaning=f"Share of observed repayment events classified as {label}",
            missing_treatment="Retain NaN when payment timing is unavailable",
        )
    for label in ("30DPD", "60DPD", "90DPD"):
        add(
            f"INSTALLMENTS_EVER_{label}",
            grouped[f"IS_{label}"].max(),
            source_field=f"IS_{label}",
            calculation="max",
            aggregation_window="all observed history",
            business_meaning=f"Whether the customer ever had an observed {label} event",
            missing_treatment="Fill 0 for applicants without history; retain NaN if timing is wholly unavailable",
        )

    for aggregation in ("mean", "max", "median", "sum"):
        values = (
            grouped["DAYS_PAST_DUE"].sum(min_count=1)
            if aggregation == "sum"
            else getattr(grouped["DAYS_PAST_DUE"], aggregation)()
        )
        add(
            f"INSTALLMENTS_DPD_{aggregation.upper()}",
            values,
            source_field="DAYS_PAST_DUE",
            calculation=aggregation,
            aggregation_window="all observed history",
            business_meaning=f"Customer-level {aggregation} days past due",
            missing_treatment="Retain NaN when payment timing is unavailable",
        )
    add(
        "INSTALLMENTS_DPD_P90",
        grouped["DAYS_PAST_DUE"].quantile(0.90),
        source_field="DAYS_PAST_DUE",
        calculation="90th percentile",
        aggregation_window="all observed history",
        business_meaning="Upper-tail repayment delay severity",
        missing_treatment="Retain NaN when payment timing is unavailable",
    )
    for aggregation in ("mean", "max"):
        add(
            f"INSTALLMENTS_DAYS_BEFORE_DUE_{aggregation.upper()}",
            getattr(grouped["DAYS_BEFORE_DUE"], aggregation)(),
            source_field="DAYS_BEFORE_DUE",
            calculation=aggregation,
            aggregation_window="all observed history",
            business_meaning=f"Customer-level {aggregation} days paid before due",
            missing_treatment="Retain NaN when payment timing is unavailable",
        )
    add(
        "INSTALLMENTS_EARLY_PAYMENT_RATE",
        grouped["IS_EARLY"].mean(),
        source_field="IS_EARLY",
        calculation="mean over events with observable payment timing",
        aggregation_window="all observed history",
        business_meaning="Share of observed repayments made before due date",
        missing_treatment="Retain NaN when payment timing is unavailable",
    )

    amount_specs = [
        ("INSTALLMENTS_AMT_DUE_SUM", "AMT_INSTALMENT", "Scheduled amount due"),
        ("INSTALLMENTS_AMT_PAID_SUM", "AMT_PAYMENT", "Observed amount paid"),
        ("INSTALLMENTS_SHORTFALL_SUM", "PAYMENT_SHORTFALL", "Observed payment shortfall"),
    ]
    for feature, field, meaning in amount_specs:
        add(
            feature,
            grouped[field].sum(min_count=1),
            source_field=field,
            calculation="sum with at least one observed value",
            aggregation_window="all observed history",
            business_meaning=meaning,
            missing_treatment="Retain NaN when all source values are missing",
        )
    add(
        "INSTALLMENTS_TOTAL_PAYMENT_RATIO",
        safe_divide(result["INSTALLMENTS_AMT_PAID_SUM"], result["INSTALLMENTS_AMT_DUE_SUM"]),
        source_field="AMT_PAYMENT / AMT_INSTALMENT",
        calculation="sum(AMT_PAYMENT) / sum(AMT_INSTALMENT), safe division",
        aggregation_window="all observed history",
        business_meaning="Aggregate share of scheduled amount actually paid",
        missing_treatment="Zero denominator and infinity become NaN",
    )
    for feature, field, meaning in [
        ("INSTALLMENTS_PAYMENT_RATIO_MEAN", "PAYMENT_RATIO", "Average event payment coverage"),
        ("INSTALLMENTS_SHORTFALL_RATIO_MEAN", "SHORTFALL_RATIO", "Average event shortfall share"),
    ]:
        add(
            feature,
            grouped[field].mean(),
            source_field=field,
            calculation="mean of safely divided event ratios",
            aggregation_window="all observed history",
            business_meaning=meaning,
            missing_treatment="Zero denominator and infinity become NaN",
        )
    for label, field, meaning in [
        ("UNDERPAID", "IS_UNDERPAID", "repayment below scheduled amount"),
        ("UNPAID", "IS_UNPAID", "missing or zero repayment amount"),
    ]:
        add(
            f"INSTALLMENTS_{label}_COUNT",
            grouped[field].sum(),
            source_field=field,
            calculation="sum",
            aggregation_window="all observed history",
            business_meaning=f"Count of events with {meaning}",
            missing_treatment="Missing AMT_PAYMENT is explicitly unpaid; underpaid remains unknown",
        )
        add(
            f"INSTALLMENTS_{label}_RATE",
            grouped[field].mean(),
            source_field=field,
            calculation="mean",
            aggregation_window="all observed history",
            business_meaning=f"Share of events with {meaning}",
            missing_treatment="Missing AMT_PAYMENT is explicitly unpaid; underpaid remains unknown",
        )

    recent_source = events.loc[
        :, [
            "SK_ID_CURR",
            "SK_ID_PREV",
            "NUM_INSTALMENT_NUMBER",
            "NUM_INSTALMENT_VERSION",
            "DAYS_INSTALMENT",
            "IS_LATE",
            "DAYS_PAST_DUE",
            "IS_UNDERPAID",
        ]
    ].sort_values(
        [
            "SK_ID_CURR",
            "DAYS_INSTALMENT",
            "SK_ID_PREV",
            "NUM_INSTALMENT_NUMBER",
            "NUM_INSTALMENT_VERSION",
        ],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    )
    recent_twelve = recent_source.groupby("SK_ID_CURR", sort=False).head(
        max(RECENT_WINDOWS)
    )
    for window in RECENT_WINDOWS:
        window_data = recent_twelve.groupby("SK_ID_CURR", sort=False).head(window)
        window_grouped = window_data.groupby("SK_ID_CURR", sort=False)
        window_note = (
            f"most recent up to {window} scheduled events ordered by "
            "DAYS_INSTALMENT descending"
        )
        for suffix, field, aggregation, meaning in [
            ("LATE_RATE", "IS_LATE", "mean", "late-payment share"),
            ("DPD_MEAN", "DAYS_PAST_DUE", "mean", "average days past due"),
            ("DPD_MAX", "DAYS_PAST_DUE", "max", "maximum days past due"),
            ("UNDERPAID_RATE", "IS_UNDERPAID", "mean", "underpayment share"),
        ]:
            add(
                f"INSTALLMENTS_RECENT_{window}_{suffix}",
                getattr(window_grouped[field], aggregation)(),
                source_field=field,
                calculation=aggregation,
                aggregation_window=window_note,
                business_meaning=f"Recent repayment {meaning}",
                missing_treatment="Retain NaN when the relevant status is unavailable",
                point_in_time_note="Window uses only non-positive scheduled due dates",
            )

    result = result.replace([np.inf, -np.inf], np.nan).reset_index()
    applicants = pd.DataFrame({"SK_ID_CURR": application_ids}).drop_duplicates()
    final = applicants.merge(result, on="SK_ID_CURR", how="left", validate="one_to_one")
    final.insert(
        1,
        "INSTALLMENTS_HAS_RECORD",
        final["INSTALLMENTS_RECORD_COUNT"].notna().astype("int8"),
    )
    dictionary_rows.insert(
        0,
        {
            "feature": "INSTALLMENTS_HAS_RECORD",
            "source_table": "installments_payments",
            "source_field": "SK_ID_CURR",
            "calculation": "1 when at least one scheduled event exists, otherwise 0",
            "aggregation_window": "all observed history",
            "business_meaning": "Whether the applicant has Installments history",
            "missing_value_treatment": "Always populated",
            "point_in_time_note": "History presence measured before or at application",
        },
    )

    zero_fill = [
        column
        for column in final.columns
        if column.endswith("_COUNT")
        or column.startswith("INSTALLMENTS_EVER_")
        or column == "INSTALLMENTS_HAS_RECORD"
    ]
    final.loc[:, zero_fill] = final.loc[:, zero_fill].fillna(0)
    for column in zero_fill:
        final[column] = final[column].astype("int32")
    numeric_columns = final.drop(columns="SK_ID_CURR").select_dtypes(include=[np.number]).columns
    final.loc[:, numeric_columns] = final.loc[:, numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    dictionary = pd.DataFrame(dictionary_rows)
    expected_features = set(final.columns).difference({"SK_ID_CURR"})
    if set(dictionary["feature"]) != expected_features:
        missing_dictionary = sorted(expected_features.difference(dictionary["feature"]))
        raise ValueError(f"Feature dictionary is incomplete: {missing_dictionary}.")
    if final["SK_ID_CURR"].duplicated().any():
        raise ValueError("Installments customer feature table contains duplicate customers.")

    diagnostics = {
        **raw_diagnostics,
        "aggregated_history_customer_count": len(result),
        "application_customer_count": len(applicants),
        "applicants_without_installments_count": int(
            final["INSTALLMENTS_HAS_RECORD"].eq(0).sum()
        ),
    }
    return final, dictionary, diagnostics
