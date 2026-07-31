"""Persistable application-only LightGBM model with native categories."""

from collections.abc import Mapping
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from src.features.application import ApplicationFeatureCleaner


MISSING_CATEGORY = "__MISSING__"
UNKNOWN_CATEGORY = "__UNKNOWN__"


class ApplicationLightGBMClassifier(ClassifierMixin, BaseEstimator):
    """Clean raw application predictors and fit LightGBM native categories."""

    def __init__(self, model_params: Mapping[str, Any] | None = None) -> None:
        self.model_params = model_params

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        eval_set: tuple[pd.DataFrame, pd.Series | np.ndarray],
        eval_metric: str = "auc",
        early_stopping_rounds: int = 100,
        log_period: int = 100,
    ) -> "ApplicationLightGBMClassifier":
        """Fit cleaning/category state on train and use validation only for stopping."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not isinstance(eval_set, tuple) or len(eval_set) != 2:
            raise ValueError("eval_set must be an (X_valid, y_valid) tuple.")
        X_valid, y_valid = eval_set
        if not isinstance(X_valid, pd.DataFrame):
            raise TypeError("Validation features must be a pandas DataFrame.")
        if list(X.columns) != list(X_valid.columns):
            raise ValueError("Train and validation raw feature schemas differ.")

        self.raw_model_features_ = list(X.columns)
        self.cleaner_ = ApplicationFeatureCleaner()
        train_clean = self.cleaner_.fit_transform(X, y)
        valid_clean = self.cleaner_.transform(X_valid)
        self.model_features_ = list(train_clean.columns)
        self.numeric_features_ = train_clean.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        self.categorical_features_ = train_clean.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()
        self.category_levels_: dict[str, list[str]] = {}

        train_prepared = self._prepare_frame(train_clean, fit_categories=True)
        valid_prepared = self._prepare_frame(valid_clean, fit_categories=False)
        self._validate_prepared_frame(train_prepared)
        self._validate_prepared_frame(valid_prepared)

        params = dict(self.model_params or {})
        self.model_ = lgb.LGBMClassifier(**params)
        callbacks = [
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                first_metric_only=True,
                verbose=True,
            ),
            lgb.log_evaluation(period=log_period),
        ]
        self.model_.fit(
            train_prepared,
            np.asarray(y),
            categorical_feature=self.categorical_features_,
            eval_set=[(valid_prepared, np.asarray(y_valid))],
            eval_metric=eval_metric,
            callbacks=callbacks,
        )
        self.best_iteration_ = int(
            self.model_.best_iteration_ or self.model_.n_estimators
        )
        self.training_sample_count_ = len(X)
        self.validation_sample_count_ = len(X_valid)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict from raw application predictors using saved category levels."""
        check_is_fitted(self, ["model_", "cleaner_", "category_levels_"])
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        missing = sorted(set(self.raw_model_features_).difference(X.columns))
        if missing:
            raise ValueError(f"Missing raw model features: {missing}.")
        clean = self.cleaner_.transform(X.loc[:, self.raw_model_features_])
        prepared = self._prepare_frame(clean, fit_categories=False)
        self._validate_prepared_frame(prepared)
        return self.model_.predict_proba(
            prepared,
            num_iteration=self.best_iteration_,
        )

    def get_feature_importance(self) -> pd.DataFrame:
        """Return split and gain importance using the best iteration."""
        check_is_fitted(self, ["model_", "best_iteration_"])
        booster = self.model_.booster_
        split = booster.feature_importance(
            importance_type="split",
            iteration=self.best_iteration_,
        )
        gain = booster.feature_importance(
            importance_type="gain",
            iteration=self.best_iteration_,
        )
        gain_total = float(gain.sum())
        table = pd.DataFrame(
            {
                "feature": booster.feature_name(),
                "split_importance": split.astype("int64"),
                "gain_importance": gain,
                "gain_importance_normalized": (
                    gain / gain_total if gain_total else np.zeros_like(gain)
                ),
            }
        )
        table["split_rank"] = (
            table["split_importance"].rank(method="min", ascending=False).astype("int64")
        )
        table["gain_rank"] = (
            table["gain_importance"].rank(method="min", ascending=False).astype("int64")
        )
        return table.sort_values(
            ["gain_rank", "split_rank", "feature"],
            ignore_index=True,
        )

    def build_feature_schema(
        self,
        *,
        target_field: str = "TARGET",
        id_field: str = "SK_ID_CURR",
    ) -> dict[str, Any]:
        """Build a JSON-serializable feature and training schema."""
        check_is_fitted(self, ["model_", "best_iteration_"])
        return {
            "raw_model_features": self.raw_model_features_,
            "model_features_after_cleaning": self.model_features_,
            "numeric_features": self.numeric_features_,
            "categorical_features": self.categorical_features_,
            "categorical_handling": {
                "method": "pandas_category_native_lightgbm",
                "missing_token": MISSING_CATEGORY,
                "unknown_token": UNKNOWN_CATEGORY,
                "vocabulary_fit_scope": "training_only",
                "category_levels": self.category_levels_,
            },
            "best_iteration": self.best_iteration_,
            "training_sample_count": self.training_sample_count_,
            "validation_sample_count": self.validation_sample_count_,
            "target_field": target_field,
            "id_field": id_field,
        }

    def _prepare_frame(
        self,
        frame: pd.DataFrame,
        *,
        fit_categories: bool,
    ) -> pd.DataFrame:
        prepared = frame.loc[:, self.model_features_].copy()
        prepared.loc[:, self.numeric_features_] = prepared.loc[
            :, self.numeric_features_
        ].replace([np.inf, -np.inf], np.nan)

        for column in self.categorical_features_:
            values = prepared[column].astype("string").fillna(MISSING_CATEGORY)
            if fit_categories:
                observed = sorted(values.dropna().unique().tolist())
                levels = observed.copy()
                for token in (MISSING_CATEGORY, UNKNOWN_CATEGORY):
                    if token not in levels:
                        levels.append(token)
                self.category_levels_[column] = levels
            levels = self.category_levels_[column]
            values = values.where(values.isin(levels), UNKNOWN_CATEGORY)
            prepared[column] = pd.Categorical(values, categories=levels)
        return prepared

    def _validate_prepared_frame(self, frame: pd.DataFrame) -> None:
        if list(frame.columns) != self.model_features_:
            raise ValueError("Prepared feature order does not match training schema.")
        numeric = frame.loc[:, self.numeric_features_]
        if np.isinf(numeric.to_numpy(dtype="float64", na_value=np.nan)).any():
            raise ValueError("Prepared numeric features contain infinity.")
        invalid_categorical = [
            column
            for column in self.categorical_features_
            if not isinstance(frame[column].dtype, pd.CategoricalDtype)
        ]
        if invalid_categorical:
            raise TypeError(
                f"Categorical dtype was not preserved for: {invalid_categorical}."
            )
