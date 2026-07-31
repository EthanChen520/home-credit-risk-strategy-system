"""Business-focused Bureau and Bureau Balance customer aggregations."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


STATUS_VALUES = ("0", "1", "2", "3", "4", "5", "C", "X")
MAJOR_CREDIT_TYPES = {
    "Consumer credit": "CONSUMER_CREDIT",
    "Credit card": "CREDIT_CARD",
    "Car loan": "CAR_LOAN",
    "Mortgage": "MORTGAGE",
    "Microloan": "MICROLOAN",
}
DATE_FIELDS = (
    "DAYS_CREDIT",
    "DAYS_CREDIT_ENDDATE",
    "DAYS_ENDDATE_FACT",
    "DAYS_CREDIT_UPDATE",
)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide with zero denominators and infinities represented as missing."""
    result = numerator.astype("float64").div(
        denominator.astype("float64").replace(0.0, np.nan)
    )
    return result.replace([np.inf, -np.inf], np.nan)


def aggregate_bureau_balance(
    bureau_balance_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Aggregate monthly Bureau Balance history to one row per Bureau account."""
    balance = pd.read_csv(
        bureau_balance_path,
        usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
        dtype={
            "SK_ID_BUREAU": "int64",
            "MONTHS_BALANCE": "int16",
            "STATUS": "category",
        },
    )
    required = {"SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"}
    missing = sorted(required.difference(balance.columns))
    if missing:
        raise ValueError(f"bureau_balance is missing columns: {missing}.")

    duplicate_pair_count = int(
        balance.duplicated(["SK_ID_BUREAU", "MONTHS_BALANCE"]).sum()
    )
    if duplicate_pair_count:
        raise ValueError(
            "bureau_balance contains "
            f"{duplicate_pair_count} duplicated (SK_ID_BUREAU, MONTHS_BALANCE) pairs."
        )
    positive_month_count = int(balance["MONTHS_BALANCE"].gt(0).sum())
    if positive_month_count:
        raise ValueError(
            f"bureau_balance contains {positive_month_count} positive MONTHS_BALANCE rows."
        )

    status_distribution = (
        balance["STATUS"]
        .astype("string")
        .value_counts(dropna=False)
        .rename_axis("status")
        .rename("row_count")
        .reset_index()
    )
    status_distribution["row_rate"] = (
        status_distribution["row_count"] / len(balance)
    )

    grouped = balance.groupby("SK_ID_BUREAU", observed=True, sort=False)
    account = grouped["MONTHS_BALANCE"].agg(
        BB_MONTH_COUNT="size",
        BB_MONTH_MIN="min",
        BB_MONTH_MAX="max",
    )
    status_counts = pd.crosstab(balance["SK_ID_BUREAU"], balance["STATUS"])
    status_counts = status_counts.reindex(columns=STATUS_VALUES, fill_value=0)
    status_counts.columns = [f"_STATUS_{status}_COUNT" for status in STATUS_VALUES]
    account = account.join(status_counts, how="left")

    for status in STATUS_VALUES:
        account[f"BB_STATUS_{status}_RATIO"] = safe_divide(
            account[f"_STATUS_{status}_COUNT"], account["BB_MONTH_COUNT"]
        )
    delinquency_columns = [f"_STATUS_{status}_COUNT" for status in "12345"]
    severe_columns = [f"_STATUS_{status}_COUNT" for status in "345"]
    account["BB_ANY_DELINQUENCY_RATIO"] = safe_divide(
        account[delinquency_columns].sum(axis=1), account["BB_MONTH_COUNT"]
    )
    account["BB_SEVERE_DELINQUENCY_RATIO"] = safe_divide(
        account[severe_columns].sum(axis=1), account["BB_MONTH_COUNT"]
    )
    account["BB_EVER_SEVERE_DELINQUENCY"] = (
        account[severe_columns].sum(axis=1).gt(0).astype("int8")
    )

    latest_index = grouped["MONTHS_BALANCE"].idxmax()
    latest_status = (
        balance.loc[latest_index, ["SK_ID_BUREAU", "STATUS"]]
        .set_index("SK_ID_BUREAU")["STATUS"]
        .astype("string")
    )
    account["BB_LATEST_STATUS"] = latest_status
    account["BB_LATEST_IS_DELINQUENT"] = (
        account["BB_LATEST_STATUS"].isin(list("12345")).astype("int8")
    )
    account["BB_LATEST_IS_SEVERE"] = (
        account["BB_LATEST_STATUS"].isin(list("345")).astype("int8")
    )
    account = account.drop(
        columns=[column for column in account.columns if column.startswith("_STATUS_")]
    ).reset_index()

    diagnostics = {
        "bureau_balance_row_count": len(balance),
        "bureau_balance_unique_account_count": int(balance["SK_ID_BUREAU"].nunique()),
        "bureau_balance_duplicate_pair_count": duplicate_pair_count,
        "bureau_balance_positive_month_count": positive_month_count,
        "bureau_balance_min_month": int(balance["MONTHS_BALANCE"].min()),
        "bureau_balance_max_month": int(balance["MONTHS_BALANCE"].max()),
    }
    return account, diagnostics, status_distribution


def build_bureau_customer_features(
    bureau: pd.DataFrame,
    balance_account_features: pd.DataFrame,
    application_ids: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate Bureau accounts to one business-focused row per applicant."""
    required = {
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "CREDIT_ACTIVE",
        "CREDIT_TYPE",
        "DAYS_CREDIT",
        "DAYS_CREDIT_ENDDATE",
        "DAYS_ENDDATE_FACT",
        "DAYS_CREDIT_UPDATE",
        "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "AMT_ANNUITY",
    }
    missing = sorted(required.difference(bureau.columns))
    if missing:
        raise ValueError(f"bureau is missing columns: {missing}.")
    if bureau["SK_ID_BUREAU"].duplicated().any():
        raise ValueError("SK_ID_BUREAU must be unique in bureau.")
    if bureau["SK_ID_CURR"].isna().any():
        raise ValueError("SK_ID_CURR contains missing values in bureau.")
    if bureau["DAYS_CREDIT"].gt(0).any():
        raise ValueError("DAYS_CREDIT contains post-application values.")

    history = bureau.copy()
    sentinel_counts: dict[str, int] = {}
    for field in DATE_FIELDS:
        sentinel_counts[field] = int(history[field].eq(365243).sum())
        history.loc[history[field].eq(365243), field] = np.nan
    positive_update_count = int(history["DAYS_CREDIT_UPDATE"].gt(0).sum())
    history.loc[history["DAYS_CREDIT_UPDATE"].gt(0), "DAYS_CREDIT_UPDATE"] = np.nan

    unmatched_balance_account_count = int(
        (~balance_account_features["SK_ID_BUREAU"].isin(history["SK_ID_BUREAU"])).sum()
    )
    history = history.merge(
        balance_account_features,
        on="SK_ID_BUREAU",
        how="left",
        validate="one_to_one",
    )
    history["_IS_ACTIVE"] = history["CREDIT_ACTIVE"].eq("Active").astype("int8")
    history["_IS_CLOSED"] = history["CREDIT_ACTIVE"].eq("Closed").astype("int8")
    history["_HAS_OVERDUE"] = (
        history["CREDIT_DAY_OVERDUE"].fillna(0).gt(0)
        | history["AMT_CREDIT_SUM_OVERDUE"].fillna(0).gt(0)
    ).astype("int8")
    history["_BB_HAS_HISTORY"] = history["BB_MONTH_COUNT"].notna().astype("int8")
    for raw_type, label in MAJOR_CREDIT_TYPES.items():
        history[f"_TYPE_{label}"] = history["CREDIT_TYPE"].eq(raw_type).astype("int8")
    history["_TYPE_OTHER"] = (
        ~history["CREDIT_TYPE"].isin(MAJOR_CREDIT_TYPES)
    ).astype("int8")

    grouped = history.groupby("SK_ID_CURR", sort=False)
    result = pd.DataFrame(index=grouped.size().index)
    dictionary_rows: list[dict[str, str]] = []

    def add(
        feature: str,
        values: pd.Series,
        *,
        source_table: str,
        source_field: str,
        calculation: str,
        business_meaning: str,
        missing_treatment: str,
        point_in_time_note: str,
    ) -> None:
        result[feature] = values
        dictionary_rows.append(
            {
                "feature": feature,
                "source_table": source_table,
                "aggregation_level": "SK_ID_CURR",
                "source_field": source_field,
                "calculation": calculation,
                "business_meaning": business_meaning,
                "missing_value_treatment": missing_treatment,
                "point_in_time_note": point_in_time_note,
            }
        )

    count_specs = {
        "BUREAU_ACCOUNT_COUNT": ("SK_ID_BUREAU", "size", "Number of Bureau accounts"),
        "BUREAU_ACTIVE_ACCOUNT_COUNT": ("_IS_ACTIVE", "sum", "Number of active accounts"),
        "BUREAU_CLOSED_ACCOUNT_COUNT": ("_IS_CLOSED", "sum", "Number of closed accounts"),
    }
    for feature, (field, aggregation, meaning) in count_specs.items():
        values = grouped[field].size() if aggregation == "size" else grouped[field].sum()
        add(
            feature,
            values,
            source_table="bureau",
            source_field=field,
            calculation=aggregation,
            business_meaning=meaning,
            missing_treatment="Fill 0 for applicants without Bureau records",
            point_in_time_note="Account status recorded at application snapshot",
        )

    for label in (*MAJOR_CREDIT_TYPES.values(), "OTHER"):
        add(
            f"BUREAU_CREDIT_TYPE_{label}_COUNT",
            grouped[f"_TYPE_{label}"].sum(),
            source_table="bureau",
            source_field="CREDIT_TYPE",
            calculation=f"Count accounts mapped to {label}",
            business_meaning=f"Exposure count for {label} credit type",
            missing_treatment="Fill 0 for applicants without Bureau records",
            point_in_time_note="Credit type is known at application snapshot",
        )

    amount_meanings = {
        "AMT_CREDIT_SUM": "Granted credit amount",
        "AMT_CREDIT_SUM_DEBT": "Outstanding debt amount",
        "AMT_CREDIT_SUM_LIMIT": "Reported credit limit",
        "AMT_CREDIT_SUM_OVERDUE": "Current overdue amount",
        "AMT_ANNUITY": "Reported annuity amount",
    }
    for field, meaning in amount_meanings.items():
        for aggregation in ("sum", "mean", "max"):
            feature = f"BUREAU_{field}_{aggregation.upper()}"
            values = (
                grouped[field].sum(min_count=1)
                if aggregation == "sum"
                else getattr(grouped[field], aggregation)()
            )
            add(
                feature,
                values,
                source_table="bureau",
                source_field=field,
                calculation=aggregation,
                business_meaning=f"Customer-level {aggregation} of {meaning.lower()}",
                missing_treatment="Retain NaN when amount is unknown or no Bureau history exists",
                point_in_time_note="Amount reported in Bureau snapshot",
            )

    time_specs = [
        ("BUREAU_DAYS_CREDIT_RECENT", "DAYS_CREDIT", "max", "Most recent prior credit opening"),
        ("BUREAU_DAYS_CREDIT_OLDEST", "DAYS_CREDIT", "min", "Oldest prior credit opening"),
        ("BUREAU_DAYS_CREDIT_MEAN", "DAYS_CREDIT", "mean", "Average prior credit opening time"),
        ("BUREAU_DAYS_CREDIT_ENDDATE_MAX", "DAYS_CREDIT_ENDDATE", "max", "Latest planned contract end date"),
        ("BUREAU_DAYS_CREDIT_ENDDATE_MEAN", "DAYS_CREDIT_ENDDATE", "mean", "Average planned contract end date"),
        ("BUREAU_DAYS_ENDDATE_FACT_RECENT", "DAYS_ENDDATE_FACT", "max", "Most recent observed contract closure"),
        ("BUREAU_DAYS_ENDDATE_FACT_MEAN", "DAYS_ENDDATE_FACT", "mean", "Average observed contract closure time"),
        ("BUREAU_DAYS_CREDIT_UPDATE_RECENT", "DAYS_CREDIT_UPDATE", "max", "Most recent pre-application Bureau update"),
        ("BUREAU_DAYS_CREDIT_UPDATE_MEAN", "DAYS_CREDIT_UPDATE", "mean", "Average pre-application Bureau update time"),
    ]
    for feature, field, aggregation, meaning in time_specs:
        point_note = (
            "Future values are planned dates known at application"
            if field == "DAYS_CREDIT_ENDDATE"
            else "Only events at or before application are retained"
        )
        add(
            feature,
            getattr(grouped[field], aggregation)(),
            source_table="bureau",
            source_field=field,
            calculation=aggregation,
            business_meaning=meaning,
            missing_treatment="365243 converted to NaN; retain other missing values",
            point_in_time_note=point_note,
        )
    add(
        "BUREAU_CREDIT_HISTORY_SPAN",
        grouped["DAYS_CREDIT"].max() - grouped["DAYS_CREDIT"].min(),
        source_table="bureau",
        source_field="DAYS_CREDIT",
        calculation="max - min",
        business_meaning="Observed span between oldest and newest credit openings",
        missing_treatment="Retain NaN when unavailable",
        point_in_time_note="Uses only non-positive opening dates",
    )

    risk_specs = [
        ("BUREAU_OVERDUE_ACCOUNT_COUNT", "_HAS_OVERDUE", "sum", "Accounts with overdue days or overdue amount"),
        ("BUREAU_CREDIT_DAY_OVERDUE_MAX", "CREDIT_DAY_OVERDUE", "max", "Maximum reported days overdue"),
        ("BUREAU_CREDIT_DAY_OVERDUE_MEAN", "CREDIT_DAY_OVERDUE", "mean", "Average reported days overdue"),
        ("BUREAU_BB_ACCOUNT_WITH_HISTORY_COUNT", "_BB_HAS_HISTORY", "sum", "Accounts with monthly balance history"),
        ("BUREAU_BB_EVER_SEVERE_ACCOUNT_COUNT", "BB_EVER_SEVERE_DELINQUENCY", "sum", "Accounts ever observed in status 3-5"),
        ("BUREAU_BB_SEVERE_RATIO_MEAN", "BB_SEVERE_DELINQUENCY_RATIO", "mean", "Average severe-delinquency month ratio"),
        ("BUREAU_BB_SEVERE_RATIO_MAX", "BB_SEVERE_DELINQUENCY_RATIO", "max", "Maximum severe-delinquency month ratio"),
        ("BUREAU_BB_ANY_DELINQUENCY_RATIO_MEAN", "BB_ANY_DELINQUENCY_RATIO", "mean", "Average delinquency month ratio"),
        ("BUREAU_BB_LATEST_DELINQUENT_ACCOUNT_COUNT", "BB_LATEST_IS_DELINQUENT", "sum", "Accounts delinquent in latest observed month"),
        ("BUREAU_BB_LATEST_SEVERE_ACCOUNT_COUNT", "BB_LATEST_IS_SEVERE", "sum", "Accounts severely delinquent in latest observed month"),
    ]
    for feature, field, aggregation, meaning in risk_specs:
        values = getattr(grouped[field], aggregation)(min_count=1) if aggregation == "sum" else getattr(grouped[field], aggregation)()
        missing_treatment = (
            "Fill 0 for applicants without Bureau records"
            if feature.endswith("_COUNT")
            else "Retain NaN when monthly history is unavailable"
        )
        add(
            feature,
            values,
            source_table="bureau_balance" if field.startswith("BB_") else "bureau",
            source_field=field,
            calculation=aggregation,
            business_meaning=meaning,
            missing_treatment=missing_treatment,
            point_in_time_note="Uses monthly statuses observed at or before application",
        )

    ratio_specs = [
        ("BUREAU_DEBT_CREDIT_RATIO", "BUREAU_AMT_CREDIT_SUM_DEBT_SUM", "BUREAU_AMT_CREDIT_SUM_SUM", "Total debt divided by total granted credit"),
        ("BUREAU_OVERDUE_CREDIT_RATIO", "BUREAU_AMT_CREDIT_SUM_OVERDUE_SUM", "BUREAU_AMT_CREDIT_SUM_SUM", "Total overdue amount divided by total granted credit"),
        ("BUREAU_ACTIVE_ACCOUNT_RATIO", "BUREAU_ACTIVE_ACCOUNT_COUNT", "BUREAU_ACCOUNT_COUNT", "Active account share"),
        ("BUREAU_CLOSED_ACCOUNT_RATIO", "BUREAU_CLOSED_ACCOUNT_COUNT", "BUREAU_ACCOUNT_COUNT", "Closed account share"),
        ("BUREAU_OVERDUE_ACCOUNT_RATIO", "BUREAU_OVERDUE_ACCOUNT_COUNT", "BUREAU_ACCOUNT_COUNT", "Share of accounts with overdue evidence"),
        ("BUREAU_BB_EVER_SEVERE_ACCOUNT_RATIO", "BUREAU_BB_EVER_SEVERE_ACCOUNT_COUNT", "BUREAU_BB_ACCOUNT_WITH_HISTORY_COUNT", "Share of balance-history accounts ever severe"),
    ]
    for feature, numerator, denominator, meaning in ratio_specs:
        add(
            feature,
            safe_divide(result[numerator], result[denominator]),
            source_table="bureau,bureau_balance" if feature.startswith("BUREAU_BB_") else "bureau",
            source_field=f"{numerator} / {denominator}",
            calculation="safe division; zero denominator -> NaN",
            business_meaning=meaning,
            missing_treatment="Retain NaN when denominator is zero or history absent",
            point_in_time_note="Built only from application-snapshot aggregates",
        )

    result = result.reset_index()
    applicants = pd.DataFrame({"SK_ID_CURR": application_ids}).drop_duplicates()
    final = applicants.merge(result, on="SK_ID_CURR", how="left", validate="one_to_one")
    final.insert(1, "BUREAU_HAS_RECORD", final["BUREAU_ACCOUNT_COUNT"].notna().astype("int8"))
    dictionary_rows.insert(
        0,
        {
            "feature": "BUREAU_HAS_RECORD",
            "source_table": "bureau",
            "aggregation_level": "SK_ID_CURR",
            "source_field": "SK_ID_BUREAU",
            "calculation": "1 when at least one account exists, otherwise 0",
            "business_meaning": "Whether the applicant has Bureau credit history",
            "missing_value_treatment": "Always populated",
            "point_in_time_note": "Presence measured at application snapshot",
        },
    )
    zero_fill = [
        column
        for column in final.columns
        if column.endswith("_COUNT") or column == "BUREAU_HAS_RECORD"
    ]
    final.loc[:, zero_fill] = final.loc[:, zero_fill].fillna(0)
    for column in zero_fill:
        final[column] = final[column].astype("int32")
    numeric = final.drop(columns="SK_ID_CURR").select_dtypes(include=[np.number])
    final.loc[:, numeric.columns] = numeric.replace([np.inf, -np.inf], np.nan)

    diagnostics = {
        "unmatched_balance_account_count": unmatched_balance_account_count,
        "bureau_positive_credit_update_count_removed": positive_update_count,
        "bureau_date_sentinel_counts": sentinel_counts,
        "bureau_customer_count": int(history["SK_ID_CURR"].nunique()),
        "aggregated_bureau_customer_count": len(result),
        "application_customer_count": len(applicants),
        "applicants_without_bureau_count": int(final["BUREAU_HAS_RECORD"].eq(0).sum()),
    }
    dictionary = pd.DataFrame(dictionary_rows)
    expected = set(final.columns).difference({"SK_ID_CURR"})
    if set(dictionary["feature"]) != expected:
        missing_dictionary = sorted(expected.difference(dictionary["feature"]))
        raise ValueError(f"Feature dictionary is incomplete: {missing_dictionary}.")
    return final, dictionary, diagnostics
