"""Binary-classification metrics and diagnostic plots."""

from collections.abc import Iterable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _validated_arrays(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true, dtype="int8")
    scores = np.asarray(y_score, dtype="float64")
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("y_true and y_score must be one-dimensional and equal length.")
    if len(labels) == 0:
        raise ValueError("At least one observation is required.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y_true must contain only 0 and 1.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("y_score must contain finite probabilities between 0 and 1.")
    return labels, scores


def calculate_ks(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calculate KS after sorting from highest to lowest predicted risk."""
    labels, scores = _validated_arrays(y_true, y_score)
    ranked = pd.DataFrame({"TARGET": labels, "PRED_DEFAULT": scores})
    grouped = (
        ranked.groupby("PRED_DEFAULT", sort=False)["TARGET"]
        .agg(sample_count="size", bad_count="sum")
        .reset_index()
        .sort_values("PRED_DEFAULT", ascending=False, ignore_index=True)
    )
    grouped["good_count"] = grouped["sample_count"] - grouped["bad_count"]
    total_bad = int(grouped["bad_count"].sum())
    total_good = int(grouped["good_count"].sum())
    if total_bad == 0 or total_good == 0:
        raise ValueError("KS requires both target classes.")

    grouped["cumulative_sample_fraction"] = (
        grouped["sample_count"].cumsum() / len(labels)
    )
    grouped["cumulative_bad_rate"] = grouped["bad_count"].cumsum() / total_bad
    grouped["cumulative_good_rate"] = grouped["good_count"].cumsum() / total_good
    grouped["ks"] = (
        grouped["cumulative_bad_rate"] - grouped["cumulative_good_rate"]
    )
    max_position = int(grouped["ks"].idxmax())
    max_row = grouped.loc[max_position]
    summary = {
        "ks": float(max_row["ks"]),
        "score_threshold": float(max_row["PRED_DEFAULT"]),
        "cumulative_sample_fraction": float(
            max_row["cumulative_sample_fraction"]
        ),
        "cumulative_bad_rate": float(max_row["cumulative_bad_rate"]),
        "cumulative_good_rate": float(max_row["cumulative_good_rate"]),
    }
    return summary, grouped


def calculate_binary_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate discrimination, calibration, and threshold metrics."""
    labels, scores = _validated_arrays(y_true, y_score)
    predictions = (scores >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    ks_summary, _ = calculate_ks(labels, scores)

    return {
        "sample_count": len(labels),
        "actual_negative_count": int((labels == 0).sum()),
        "actual_positive_count": int((labels == 1).sum()),
        "actual_default_rate": float(labels.mean()),
        "mean_predicted_default": float(scores.mean()),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "ks": ks_summary["ks"],
        "ks_score_threshold": ks_summary["score_threshold"],
        "ks_sample_fraction": ks_summary["cumulative_sample_fraction"],
        "ks_cumulative_bad_rate": ks_summary["cumulative_bad_rate"],
        "ks_cumulative_good_rate": ks_summary["cumulative_good_rate"],
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, scores)),
        "classification_threshold": float(threshold),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
    }


def build_threshold_table(
    y_true: Iterable[int],
    y_score: Iterable[float],
    thresholds: Iterable[float] = tuple(np.arange(0.1, 1.0, 0.1)),
) -> pd.DataFrame:
    """Build classification diagnostics for a sequence of risk thresholds."""
    labels, scores = _validated_arrays(y_true, y_score)
    records = []

    for threshold in thresholds:
        if not 0 <= threshold <= 1:
            raise ValueError("Every threshold must be between 0 and 1.")
        predictions = (scores >= threshold).astype("int8")
        tn, fp, fn, tp = confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).ravel()
        predicted_bad_count = int(predictions.sum())
        predicted_good_count = len(predictions) - predicted_bad_count
        specificity = tn / (tn + fp) if (tn + fp) else np.nan
        false_positive_rate = fp / (fp + tn) if (fp + tn) else np.nan
        false_negative_rate = fn / (fn + tp) if (fn + tp) else np.nan
        records.append(
            {
                "threshold": float(threshold),
                "predicted_bad_count": predicted_bad_count,
                "predicted_good_count": predicted_good_count,
                "predicted_bad_rate": predicted_bad_count / len(predictions),
                "precision": precision_score(
                    labels, predictions, zero_division=0
                ),
                "recall": recall_score(labels, predictions, zero_division=0),
                "specificity": specificity,
                "f1": f1_score(labels, predictions, zero_division=0),
                "false_positive_rate": false_positive_rate,
                "false_negative_rate": false_negative_rate,
                "true_positive": int(tp),
                "false_positive": int(fp),
                "true_negative": int(tn),
                "false_negative": int(fn),
            }
        )
    return pd.DataFrame.from_records(records)


def plot_roc_curve(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> Figure:
    """Plot the validation ROC curve."""
    labels, scores = _validated_arrays(y_true, y_score)
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}", color="#1f77b4")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Validation ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pr_curve(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> Figure:
    """Plot the validation precision-recall curve."""
    labels, scores = _validated_arrays(y_true, y_score)
    precision, recall, _ = precision_recall_curve(labels, scores)
    average_precision = average_precision_score(labels, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, label=f"PR-AUC = {average_precision:.4f}", color="#ff7f0e")
    ax.axhline(labels.mean(), linestyle="--", color="gray", label="Default-rate baseline")
    ax.set(xlabel="Recall", ylabel="Precision", title="Validation Precision-Recall Curve")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_ks_curve(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> Figure:
    """Plot cumulative bad/good distributions used by the KS statistic."""
    summary, curve = calculate_ks(y_true, y_score)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        curve["cumulative_sample_fraction"],
        curve["cumulative_bad_rate"],
        label="Cumulative bad customers",
        color="#d62728",
    )
    ax.plot(
        curve["cumulative_sample_fraction"],
        curve["cumulative_good_rate"],
        label="Cumulative good customers",
        color="#2ca02c",
    )
    x = summary["cumulative_sample_fraction"]
    ax.vlines(
        x,
        summary["cumulative_good_rate"],
        summary["cumulative_bad_rate"],
        linestyle="--",
        color="black",
        label=f"KS = {summary['ks']:.4f}",
    )
    ax.set(
        xlabel="Cumulative Sample Fraction (High to Low Risk)",
        ylabel="Cumulative Class Fraction",
        title="Validation KS Curve",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_probability_distribution(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> Figure:
    """Plot predicted default-probability distributions by actual target."""
    labels, scores = _validated_arrays(y_true, y_score)
    plot_data = pd.DataFrame(
        {
            "Predicted default probability": scores,
            "Actual TARGET": labels.astype(str),
        }
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(
        data=plot_data,
        x="Predicted default probability",
        hue="Actual TARGET",
        bins=50,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        ax=ax,
    )
    ax.set_title("Validation Score Distribution by Actual TARGET")
    fig.tight_layout()
    return fig
