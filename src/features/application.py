"""Leakage-safe, stateless cleaning for Home Credit application features."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


RATIO_DEFINITIONS: dict[str, tuple[str, str]] = {
    "CREDIT_INCOME_RATIO": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "ANNUITY_INCOME_RATIO": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "ANNUITY_CREDIT_RATIO": ("AMT_ANNUITY", "AMT_CREDIT"),
    "EMPLOYED_BIRTH_RATIO": ("DAYS_EMPLOYED", "DAYS_BIRTH"),
}


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two series, returning NaN for zero denominators and infinities."""
    safe_denominator = denominator.astype("float64").replace(0.0, np.nan)
    result = numerator.astype("float64").div(safe_denominator)
    return result.replace([np.inf, -np.inf], np.nan)


class ApplicationFeatureCleaner(TransformerMixin, BaseEstimator):
    """Clean application fields and add a small set of business ratios."""

    def __init__(
        self,
        sentinel_value: int | float = 365243,
        excluded_columns: Sequence[str] = ("TARGET", "SK_ID_CURR"),
    ) -> None:
        self.sentinel_value = sentinel_value
        self.excluded_columns = excluded_columns

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
    ) -> "ApplicationFeatureCleaner":
        """Validate the input schema; no statistics are learned."""
        frame = self._validate_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return cleaned application predictors without target or customer ID."""
        frame = self._validate_frame(X).copy()

        frame["DAYS_EMPLOYED_ANOMALY"] = (
            frame["DAYS_EMPLOYED"].eq(self.sentinel_value).astype("int8")
        )
        frame.loc[
            frame["DAYS_EMPLOYED"].eq(self.sentinel_value),
            "DAYS_EMPLOYED",
        ] = np.nan

        for feature, (numerator, denominator) in RATIO_DEFINITIONS.items():
            frame[feature] = safe_divide(frame[numerator], frame[denominator])

        frame = frame.drop(
            columns=[
                column
                for column in self.excluded_columns
                if column in frame.columns
            ]
        )
        numeric = frame.select_dtypes(include=[np.number])
        if np.isinf(numeric.to_numpy(dtype="float64", na_value=np.nan)).any():
            raise ValueError("Application feature cleaning produced an infinite value.")
        return frame

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Return output feature names for sklearn inspection."""
        features = list(
            input_features
            if input_features is not None
            else getattr(self, "feature_names_in_", ())
        )
        features = [
            feature
            for feature in features
            if feature not in self.excluded_columns
        ]
        for added in ("DAYS_EMPLOYED_ANOMALY", *RATIO_DEFINITIONS):
            if added not in features:
                features.append(added)
        return np.asarray(features, dtype=object)

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "ApplicationFeatureCleaner requires a pandas DataFrame so column "
                "names and dtypes are preserved."
            )
        required = {
            "DAYS_EMPLOYED",
            "DAYS_BIRTH",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "AMT_INCOME_TOTAL",
        }
        missing = sorted(required.difference(X.columns))
        if missing:
            raise ValueError(f"Missing required application columns: {missing}.")
        return X
