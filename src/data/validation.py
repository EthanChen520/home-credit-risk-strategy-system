"""Reusable validation and data-quality summaries for tabular datasets."""

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd


def validate_required_columns(
    data: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Raise a clear error when one or more required columns are absent."""
    required = list(required_columns)
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "Missing required columns: "
            f"{missing}. Available column count: {len(data.columns)}."
        )


def validate_unique_key(data: pd.DataFrame, key: str = "SK_ID_CURR") -> int:
    """Validate key uniqueness and return the number of duplicated rows."""
    validate_required_columns(data, [key])
    duplicate_count = int(data[key].duplicated(keep=False).sum())
    if duplicate_count:
        duplicate_values = int(data.loc[data[key].duplicated(keep=False), key].nunique())
        raise ValueError(
            f"Key '{key}' is not unique: {duplicate_count} rows belong to "
            f"{duplicate_values} duplicated key values."
        )
    return duplicate_count


def summarize_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and rates, ordered from highest to lowest rate."""
    missing_count = data.isna().sum()
    summary = pd.DataFrame(
        {
            "variable": missing_count.index,
            "missing_count": missing_count.to_numpy(dtype="int64"),
            "missing_rate": (missing_count / len(data)).to_numpy(dtype="float64"),
        }
    )
    return summary.sort_values(
        ["missing_rate", "missing_count", "variable"],
        ascending=[False, False, True],
        ignore_index=True,
    )


def summarize_non_finite(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize positive and negative infinity without counting ordinary NaN."""
    numeric = data.select_dtypes(include=[np.number])
    records: list[dict[str, Any]] = []

    for column in numeric.columns:
        values = numeric[column].to_numpy(dtype="float64", na_value=np.nan)
        positive_count = int(np.isposinf(values).sum())
        negative_count = int(np.isneginf(values).sum())
        issue_count = positive_count + negative_count
        records.append(
            {
                "variable": column,
                "positive_inf_count": positive_count,
                "negative_inf_count": negative_count,
                "non_finite_count": issue_count,
                "non_finite_rate": issue_count / len(data),
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "variable",
            "positive_inf_count",
            "negative_inf_count",
            "non_finite_count",
            "non_finite_rate",
        ],
    ).sort_values(
        ["non_finite_rate", "variable"],
        ascending=[False, True],
        ignore_index=True,
    )


def summarize_sentinel_values(
    data: pd.DataFrame,
    date_columns: Iterable[str] | None = None,
    sentinel: int | float = 365243,
) -> pd.DataFrame:
    """Summarize sentinel occurrences in supplied or automatically found DAYS columns."""
    columns = (
        list(date_columns)
        if date_columns is not None
        else [column for column in data.columns if column.startswith("DAYS_")]
    )
    validate_required_columns(data, columns)

    records = []
    for column in columns:
        sentinel_count = int(data[column].eq(sentinel).sum())
        records.append(
            {
                "variable": column,
                "sentinel_value": sentinel,
                "sentinel_count": sentinel_count,
                "sentinel_rate": sentinel_count / len(data),
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "variable",
            "sentinel_value",
            "sentinel_count",
            "sentinel_rate",
        ],
    ).sort_values(
        ["sentinel_rate", "variable"],
        ascending=[False, True],
        ignore_index=True,
    )


def validate_binary_target(
    data: pd.DataFrame,
    target: str = "TARGET",
) -> dict[str, int | float]:
    """Validate a non-missing 0/1 target and return class counts and default rate."""
    validate_required_columns(data, [target])
    missing_count = int(data[target].isna().sum())
    if missing_count:
        raise ValueError(f"Target '{target}' contains {missing_count} missing values.")

    observed = set(data[target].unique().tolist())
    unexpected = observed.difference({0, 1})
    if unexpected:
        raise ValueError(
            f"Target '{target}' must contain only 0 and 1; found {sorted(unexpected)}."
        )

    negative_count = int(data[target].eq(0).sum())
    positive_count = int(data[target].eq(1).sum())
    return {
        "negative_count": negative_count,
        "positive_count": positive_count,
        "default_rate": positive_count / len(data),
    }
