"""Lightweight, no-training AUC and profit comparison for the public micro topic."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.evaluation import calculate_binary_metrics
from src.strategy import (
    assign_risk_segments,
    build_strategy_customer_results,
    select_approval_strategies,
    simulate_approval_cutoffs,
    validate_prediction_data,
)
from src.strategy.profit import (
    BASE_ASSUMPTIONS,
    build_approval_profit_curve,
    build_customer_profit_table,
    validate_and_merge_profit_inputs,
)


EXPECTED_ROWS = 61_503
REJECT_RATES = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"

COMPARISON_PATH = TABLES_DIR / "micro_topic_model_profit_comparison.csv"
DIFFERENCES_PATH = TABLES_DIR / "micro_topic_model_profit_differences.csv"
VALIDATION_PATH = TABLES_DIR / "micro_topic_data_validation.csv"
FIGURE_1_PATH = FIGURES_DIR / "micro_topic_figure_1_model_metrics.png"
FIGURE_2_PATH = FIGURES_DIR / "micro_topic_figure_2_threshold_profit.png"
FIGURE_3_PATH = FIGURES_DIR / "micro_topic_figure_3_model_profit_comparison.png"
REPORT_PATH = REPORTS_DIR / "micro_topic_auc_profit_results.md"

MODEL_SPECS = (
    {
        "model": "Logistic Regression",
        "feature_scope": "Application-only",
        "filename": "logistic_valid_predictions.csv",
    },
    {
        "model": "LightGBM",
        "feature_scope": "Application-only",
        "filename": "lightgbm_valid_predictions.csv",
    },
    {
        "model": "Final LightGBM",
        "feature_scope": "Application + Bureau + Installments",
        "filename": "lightgbm_application_bureau_installments_valid_predictions.csv",
    },
)

COLORS = {
    "Logistic Regression": "#3B6FB6",
    "LightGBM": "#E28E2C",
    "Final LightGBM": "#2A9D75",
}
MARKERS = {
    "Logistic Regression": "o",
    "LightGBM": "s",
    "Final LightGBM": "^",
}


def add_check(
    rows: list[dict[str, object]],
    category: str,
    check_name: str,
    actual: object,
    expected: object,
    passed: bool,
    *,
    model: str = "ALL",
    notes: str = "",
) -> None:
    """Append one auditable validation check."""
    rows.append(
        {
            "check_category": category,
            "check_name": check_name,
            "model": model,
            "actual_value": actual,
            "expected_value": expected,
            "status": "PASS" if passed else "FAIL",
            "notes": notes,
        }
    )


def save_and_require_checks(rows: list[dict[str, object]]) -> None:
    """Persist validation evidence and stop on any failed critical check."""
    validation = pd.DataFrame.from_records(rows)
    validation.to_csv(VALIDATION_PATH, index=False)
    failures = validation.loc[validation["status"].ne("PASS")]
    if not failures.empty:
        failed_names = ", ".join(failures["check_name"].astype(str).tolist())
        raise RuntimeError(f"Critical data validation failed: {failed_names}")


def validate_assumptions(rows: list[dict[str, object]]) -> None:
    """Require the existing CSV assumptions to match the imported constants."""
    path = TABLES_DIR / "profit_assumptions.csv"
    existing = pd.read_csv(path).set_index("parameter")
    expected_names = set(BASE_ASSUMPTIONS)
    actual_names = set(existing.index)
    add_check(
        rows,
        "economic_assumptions",
        "parameter_name_set_matches_BASE_ASSUMPTIONS",
        sorted(actual_names),
        sorted(expected_names),
        actual_names == expected_names,
        notes=str(path.relative_to(PROJECT_ROOT)),
    )
    for name, details in BASE_ASSUMPTIONS.items():
        if name not in existing.index:
            continue
        actual_value = float(existing.loc[name, "base_value"])
        expected_value = float(details["value"])
        add_check(
            rows,
            "economic_assumptions",
            f"{name}_value",
            actual_value,
            expected_value,
            np.isclose(actual_value, expected_value, rtol=0.0, atol=1e-12),
        )
        actual_unit = str(existing.loc[name, "unit"])
        expected_unit = str(details["unit"])
        add_check(
            rows,
            "economic_assumptions",
            f"{name}_unit",
            actual_unit,
            expected_unit,
            actual_unit == expected_unit,
        )
    all_simulated = existing["source_type"].eq("Simulated assumption").all()
    add_check(
        rows,
        "economic_assumptions",
        "all_assumptions_marked_simulated",
        bool(all_simulated),
        True,
        bool(all_simulated),
    )


def load_and_validate_predictions(
    rows: list[dict[str, object]],
) -> dict[str, pd.DataFrame]:
    """Load frozen validation predictions and enforce identity checks."""
    predictions: dict[str, pd.DataFrame] = {}
    for spec in MODEL_SPECS:
        model = str(spec["model"])
        path = PREDICTIONS_DIR / str(spec["filename"])
        frame = pd.read_csv(path)
        predictions[model] = frame
        required = {"SK_ID_CURR", "TARGET", "PRED_DEFAULT", "DATA_SPLIT"}
        add_check(rows, "prediction_file", "required_columns", sorted(frame.columns), sorted(required), required.issubset(frame.columns), model=model)
        add_check(rows, "prediction_file", "row_count", len(frame), EXPECTED_ROWS, len(frame) == EXPECTED_ROWS, model=model)
        add_check(rows, "prediction_file", "unique_SK_ID_CURR", frame["SK_ID_CURR"].nunique(), EXPECTED_ROWS, frame["SK_ID_CURR"].nunique() == EXPECTED_ROWS, model=model)
        duplicate_count = int(frame["SK_ID_CURR"].duplicated().sum())
        add_check(rows, "prediction_file", "duplicate_SK_ID_CURR", duplicate_count, 0, duplicate_count == 0, model=model)
        split_values = sorted(frame["DATA_SPLIT"].dropna().unique().tolist())
        add_check(rows, "prediction_file", "DATA_SPLIT_values", split_values, ["valid"], split_values == ["valid"], model=model)
        target_values = sorted(frame["TARGET"].dropna().unique().tolist())
        add_check(rows, "prediction_file", "TARGET_values", target_values, [0, 1], target_values == [0, 1], model=model)
        finite_and_bounded = bool(np.isfinite(frame["PRED_DEFAULT"]).all() and frame["PRED_DEFAULT"].between(0, 1).all())
        add_check(rows, "prediction_file", "PRED_DEFAULT_finite_and_bounded", finite_and_bounded, True, finite_and_bounded, model=model)

    baseline = predictions["Logistic Regression"].sort_values("SK_ID_CURR").reset_index(drop=True)
    for model, frame in predictions.items():
        ordered = frame.sort_values("SK_ID_CURR").reset_index(drop=True)
        ids_equal = ordered["SK_ID_CURR"].equals(baseline["SK_ID_CURR"])
        targets_equal = ordered["TARGET"].equals(baseline["TARGET"])
        add_check(rows, "cross_model", "SK_ID_CURR_exact_match", ids_equal, True, ids_equal, model=model)
        add_check(rows, "cross_model", "TARGET_exact_match", targets_equal, True, targets_equal, model=model)

    add_check(
        rows,
        "analysis_scope",
        "no_training_or_refit",
        "saved validation predictions only",
        "saved validation predictions only",
        True,
        notes="The script imports no estimator and calls no fit method.",
    )
    return predictions


def validate_application_merge(
    rows: list[dict[str, object]],
    predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Read the approved amount fields and verify one-to-one validation merges."""
    application_path = DATA_RAW_DIR / "application_train.csv"
    amounts = pd.read_csv(
        application_path,
        usecols=["SK_ID_CURR", "TARGET", "AMT_CREDIT", "AMT_ANNUITY"],
    )
    duplicate_count = int(amounts["SK_ID_CURR"].duplicated().sum())
    add_check(rows, "application_merge", "application_SK_ID_CURR_duplicates", duplicate_count, 0, duplicate_count == 0)
    for model, frame in predictions.items():
        merged = frame[["SK_ID_CURR", "TARGET"]].merge(
            amounts,
            on="SK_ID_CURR",
            how="left",
            suffixes=("_prediction", "_application"),
            validate="one_to_one",
        )
        row_ok = len(merged) == EXPECTED_ROWS
        amount_complete = bool(merged["AMT_CREDIT"].notna().all())
        annuity_merged = "AMT_ANNUITY" in merged.columns and len(merged["AMT_ANNUITY"]) == EXPECTED_ROWS
        target_ok = bool(merged["TARGET_prediction"].equals(merged["TARGET_application"]))
        add_check(rows, "application_merge", "merged_row_count", len(merged), EXPECTED_ROWS, row_ok, model=model)
        add_check(rows, "application_merge", "AMT_CREDIT_complete", amount_complete, True, amount_complete, model=model)
        add_check(
            rows,
            "application_merge",
            "AMT_ANNUITY_merged_rows",
            len(merged["AMT_ANNUITY"]) if "AMT_ANNUITY" in merged.columns else 0,
            EXPECTED_ROWS,
            annuity_merged,
            model=model,
            notes=f"Missing AMT_ANNUITY rows retained: {int(merged['AMT_ANNUITY'].isna().sum()) if 'AMT_ANNUITY' in merged.columns else 'N/A'}",
        )
        add_check(rows, "application_merge", "TARGET_matches_application", target_ok, True, target_ok, model=model)
    return amounts


def build_model_curves(
    rows: list[dict[str, object]],
    predictions: dict[str, pd.DataFrame],
    application_amounts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse the existing segmentation, approval and profit functions."""
    outputs: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, object]] = []
    specs_by_model = {str(spec["model"]): spec for spec in MODEL_SPECS}

    for model, frame in predictions.items():
        validate_prediction_data(frame, expected_rows=EXPECTED_ROWS)
        metrics = calculate_binary_metrics(frame["TARGET"], frame["PRED_DEFAULT"])
        segmented = assign_risk_segments(frame)

        bad_mean = float(frame.loc[frame["TARGET"].eq(1), "PRED_DEFAULT"].mean())
        good_mean = float(frame.loc[frame["TARGET"].eq(0), "PRED_DEFAULT"].mean())
        decile_rates = segmented.groupby("risk_order", observed=True)["TARGET"].mean()
        direction_ok = bool(metrics["roc_auc"] > 0.5 and bad_mean > good_mean and decile_rates.loc[10] > decile_rates.loc[1])
        add_check(
            rows,
            "score_direction",
            "higher_PRED_DEFAULT_means_higher_risk",
            f"AUC={metrics['roc_auc']:.6f}; bad_mean={bad_mean:.6f}; good_mean={good_mean:.6f}; D10>D1={decile_rates.loc[10] > decile_rates.loc[1]}",
            "AUC>0.5, bad_mean>good_mean, D10 bad rate>D1",
            direction_ok,
            model=model,
        )

        cutoffs = simulate_approval_cutoffs(segmented, reject_rates=REJECT_RATES)
        selected = select_approval_strategies(cutoffs)
        strategy_customers = build_strategy_customer_results(segmented, selected)
        profit_input = validate_and_merge_profit_inputs(strategy_customers, application_amounts)
        customer_profit = build_customer_profit_table(profit_input, BASE_ASSUMPTIONS)
        profit_curve = build_approval_profit_curve(customer_profit, cutoffs)
        curve = pd.DataFrame(
            {
                "model": model,
                "feature_scope": str(specs_by_model[model]["feature_scope"]),
                "roc_auc": float(metrics["roc_auc"]),
                "ks": float(metrics["ks"]),
                "target_rejection_rate": profit_curve["reject_rate_target"].astype(float),
                "actual_rejection_rate": profit_curve["rejected_count"].astype(int) / EXPECTED_ROWS,
                "approval_rate": profit_curve["approval_rate"].astype(float),
                "approved_count": profit_curve["approved_count"].astype(int),
                "rejected_count": profit_curve["rejected_count"].astype(int),
                "approved_bad_rate": profit_curve["approved_bad_rate"].astype(float),
                "bad_capture_rate": profit_curve["bad_capture_rate"].astype(float),
                "good_rejection_rate": profit_curve["good_rejection_rate"].astype(float),
                "total_realized_backtest_profit": profit_curve["total_realized_profit"].astype(float),
                "total_expected_simulated_profit": profit_curve["total_expected_profit"].astype(float),
            }
        )
        outputs.append(curve)
        metrics_rows.append(
            {
                "model": model,
                "feature_scope": specs_by_model[model]["feature_scope"],
                "roc_auc": float(metrics["roc_auc"]),
                "ks": float(metrics["ks"]),
            }
        )

    comparison = pd.concat(outputs, ignore_index=True)
    metrics_table = pd.DataFrame.from_records(metrics_rows)
    return comparison, metrics_table


def reconcile_final_curve(rows: list[dict[str, object]], comparison: pd.DataFrame) -> None:
    """Tie the recomputed final-model curve to the existing frozen output."""
    existing = pd.read_csv(TABLES_DIR / "approval_profit_curve.csv").sort_values("reject_rate_target").reset_index(drop=True)
    current = comparison.loc[comparison["model"].eq("Final LightGBM")].sort_values("target_rejection_rate").reset_index(drop=True)
    checks = {
        "approval_rate": (current["approval_rate"], existing["approval_rate"]),
        "approved_bad_rate": (current["approved_bad_rate"], existing["approved_bad_rate"]),
        "bad_capture_rate": (current["bad_capture_rate"], existing["bad_capture_rate"]),
        "good_rejection_rate": (current["good_rejection_rate"], existing["good_rejection_rate"]),
        "total_realized_profit": (current["total_realized_backtest_profit"], existing["total_realized_profit"]),
        "total_expected_profit": (current["total_expected_simulated_profit"], existing["total_expected_profit"]),
    }
    for name, (new_values, old_values) in checks.items():
        max_diff = float(np.max(np.abs(new_values.to_numpy(dtype=float) - old_values.to_numpy(dtype=float))))
        tolerance = 1e-6 if "profit" in name else 1e-12
        add_check(rows, "reconciliation", f"final_curve_{name}_max_abs_difference", max_diff, 0.0, max_diff <= tolerance)


def build_differences(comparison: pd.DataFrame) -> pd.DataFrame:
    """Build wide same-rejection-rate differences versus Logistic Regression."""
    baseline = comparison.loc[comparison["model"].eq("Logistic Regression")].set_index("target_rejection_rate")
    app_lgbm = comparison.loc[comparison["model"].eq("LightGBM")].set_index("target_rejection_rate")
    final_lgbm = comparison.loc[comparison["model"].eq("Final LightGBM")].set_index("target_rejection_rate")
    index = baseline.index
    output = pd.DataFrame(
        {
            "target_rejection_rate": index,
            "approval_rate": baseline.loc[index, "approval_rate"].to_numpy(),
            "lightgbm_app_auc_diff_vs_logistic": app_lgbm.loc[index, "roc_auc"].to_numpy() - baseline.loc[index, "roc_auc"].to_numpy(),
            "lightgbm_app_ks_diff_vs_logistic": app_lgbm.loc[index, "ks"].to_numpy() - baseline.loc[index, "ks"].to_numpy(),
            "lightgbm_app_realized_profit_diff_vs_logistic": app_lgbm.loc[index, "total_realized_backtest_profit"].to_numpy() - baseline.loc[index, "total_realized_backtest_profit"].to_numpy(),
            "lightgbm_app_expected_profit_diff_vs_logistic": app_lgbm.loc[index, "total_expected_simulated_profit"].to_numpy() - baseline.loc[index, "total_expected_simulated_profit"].to_numpy(),
            "lightgbm_app_approved_bad_rate_diff_vs_logistic": app_lgbm.loc[index, "approved_bad_rate"].to_numpy() - baseline.loc[index, "approved_bad_rate"].to_numpy(),
            "lightgbm_app_bad_capture_rate_diff_vs_logistic": app_lgbm.loc[index, "bad_capture_rate"].to_numpy() - baseline.loc[index, "bad_capture_rate"].to_numpy(),
            "lightgbm_app_good_rejection_rate_diff_vs_logistic": app_lgbm.loc[index, "good_rejection_rate"].to_numpy() - baseline.loc[index, "good_rejection_rate"].to_numpy(),
            "final_lgbm_auc_diff_vs_logistic": final_lgbm.loc[index, "roc_auc"].to_numpy() - baseline.loc[index, "roc_auc"].to_numpy(),
            "final_lgbm_ks_diff_vs_logistic": final_lgbm.loc[index, "ks"].to_numpy() - baseline.loc[index, "ks"].to_numpy(),
            "final_lgbm_realized_profit_diff_vs_logistic": final_lgbm.loc[index, "total_realized_backtest_profit"].to_numpy() - baseline.loc[index, "total_realized_backtest_profit"].to_numpy(),
            "final_lgbm_expected_profit_diff_vs_logistic": final_lgbm.loc[index, "total_expected_simulated_profit"].to_numpy() - baseline.loc[index, "total_expected_simulated_profit"].to_numpy(),
            "final_lgbm_approved_bad_rate_diff_vs_logistic": final_lgbm.loc[index, "approved_bad_rate"].to_numpy() - baseline.loc[index, "approved_bad_rate"].to_numpy(),
            "final_lgbm_bad_capture_rate_diff_vs_logistic": final_lgbm.loc[index, "bad_capture_rate"].to_numpy() - baseline.loc[index, "bad_capture_rate"].to_numpy(),
            "final_lgbm_good_rejection_rate_diff_vs_logistic": final_lgbm.loc[index, "good_rejection_rate"].to_numpy() - baseline.loc[index, "good_rejection_rate"].to_numpy(),
        }
    ).reset_index(drop=True)
    return output


def configure_plot_style() -> None:
    """Set a restrained Chinese-capable publication style."""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure_1(metrics: pd.DataFrame) -> None:
    """Plot same-feature-scope AUC and KS bars."""
    data = metrics.loc[metrics["model"].isin(["Logistic Regression", "LightGBM"])].set_index("model")
    models = ["Logistic Regression", "LightGBM"]
    metric_names = ["ROC-AUC", "KS"]
    values = np.array([[data.loc[m, "roc_auc"], data.loc[m, "ks"]] for m in models])
    x = np.arange(len(metric_names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
    for idx, model in enumerate(models):
        bars = ax.bar(x + (idx - 0.5) * width, values[idx], width, label=model, color=COLORS[model])
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    ax.set_title("相同 Application 特征范围：模型排序指标对比", pad=16)
    ax.set_ylabel("指标值")
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 0.86)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right")
    fig.text(0.5, 0.02, "注：两模型使用同一固定验证集；PRED_DEFAULT 为未校准风险排序分数。", ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0.03, 0.06, 0.98, 0.98))
    fig.savefig(FIGURE_1_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_figure_2(comparison: pd.DataFrame) -> None:
    """Plot the final-model approval-rate and realized-label backtest curve."""
    data = comparison.loc[comparison["model"].eq("Final LightGBM")].sort_values("approval_rate")
    x = data["approval_rate"].to_numpy() * 100
    y = data["total_realized_backtest_profit"].to_numpy() / 1e8
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
    ax.plot(x, y, color=COLORS["Final LightGBM"], marker="o", linewidth=2.5, markersize=6)
    ax.set_title("Final LightGBM：通过率与模拟历史标签回测利润", pad=16)
    ax.set_xlabel("实际通过率（%）")
    ax.set_ylabel("模拟历史标签回测利润（亿元模拟货币单位）")
    ax.grid(alpha=0.2)
    ax.set_xlim(min(x) - 2, max(x) + 2)
    frozen = pd.read_csv(TABLES_DIR / "approval_strategy_comparison.csv")
    label_positions = {
        "No Rejection": (94.0, 19.3),
        "Lenient": (82.5, 25.55),
        "Balanced": (71.7, 23.05),
        "Strict": (57.0, 21.2),
    }
    for row in frozen.itertuples(index=False):
        target = float(row.reject_rate_target)
        point = data.loc[np.isclose(data["target_rejection_rate"], target)].iloc[0]
        px = float(point.approval_rate) * 100
        py = float(point.total_realized_backtest_profit) / 1e8
        ax.scatter([px], [py], s=70, color="#B1443C", zorder=4, edgecolor="white", linewidth=0.8)
        ax.annotate(
            str(row.strategy_name),
            (px, py),
            xytext=label_positions[str(row.strategy_name)],
            textcoords="data",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.8},
            fontsize=9,
        )
    fig.text(0.5, 0.02, "注：使用验证集历史 TARGET 与模拟经济参数计算；不是金融机构真实利润。", ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0.03, 0.06, 0.98, 0.98))
    fig.savefig(FIGURE_2_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_figure_3(comparison: pd.DataFrame) -> None:
    """Plot same-target-rejection realized-label backtest profits by model."""
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
    for spec in MODEL_SPECS:
        model = str(spec["model"])
        data = comparison.loc[comparison["model"].eq(model)].sort_values("target_rejection_rate")
        ax.plot(
            data["target_rejection_rate"] * 100,
            data["total_realized_backtest_profit"] / 1e8,
            label=model,
            color=COLORS[model],
            marker=MARKERS[model],
            linewidth=2.2,
            markersize=5.5,
        )
    ax.set_title("相同目标拒绝率下：三个模型的模拟历史标签回测利润", pad=16)
    ax.set_xlabel("目标拒绝率（%）")
    ax.set_ylabel("模拟历史标签回测利润（亿元模拟货币单位）")
    ax.set_xticks(np.array(REJECT_RATES) * 100)
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.text(
        0.5,
        0.018,
        "注：全部经济参数为模拟假设；Final LightGBM 额外包含 Bureau 与 Installments 特征，不能作纯算法归因。",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0.03, 0.07, 0.98, 0.98))
    fig.savefig(FIGURE_3_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def format_rate_list(values: pd.Series) -> str:
    """Format rejection rates for report prose."""
    if values.empty:
        return "无"
    return "、".join(f"{value:.0%}" for value in values.tolist())


def write_report(comparison: pd.DataFrame, differences: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Write the requested evidence-backed result report."""
    metric_lookup = metrics.set_index("model")
    app_lower = differences.loc[differences["lightgbm_app_realized_profit_diff_vs_logistic"].lt(-0.5), "target_rejection_rate"]
    final_lower = differences.loc[differences["final_lgbm_realized_profit_diff_vs_logistic"].lt(-0.5), "target_rejection_rate"]
    app_higher = differences.loc[differences["lightgbm_app_realized_profit_diff_vs_logistic"].gt(0.5), "target_rejection_rate"]
    final_higher = differences.loc[differences["final_lgbm_realized_profit_diff_vs_logistic"].gt(0.5), "target_rejection_rate"]
    app_min_row = differences.loc[differences["lightgbm_app_realized_profit_diff_vs_logistic"].idxmin()]

    maxima = (
        comparison.loc[comparison.groupby("model")["total_realized_backtest_profit"].idxmax(), ["model", "target_rejection_rate", "approval_rate", "total_realized_backtest_profit"]]
        .set_index("model")
    )
    same_scope_auc_delta = float(metric_lookup.loc["LightGBM", "roc_auc"] - metric_lookup.loc["Logistic Regression", "roc_auc"])
    same_scope_ks_delta = float(metric_lookup.loc["LightGBM", "ks"] - metric_lookup.loc["Logistic Regression", "ks"])
    empirical_counterexample = not app_lower.empty or not final_lower.empty
    title_support = (
        "支持，但反例幅度有限。Application-only LightGBM 虽然 AUC 更高，"
        f"在 {app_min_row.target_rejection_rate:.0%} 目标拒绝率下的模拟历史标签回测利润却比 Logistic 低 "
        f"{abs(app_min_row.lightgbm_app_realized_profit_diff_vs_logistic):,.0f} 模拟货币单位（约 "
        f"{abs(app_min_row.lightgbm_app_realized_profit_diff_vs_logistic) / 1e8:.4f} 亿元模拟货币单位）。"
        if empirical_counterexample
        else "部分支持。结果证明利润峰值依赖阈值，但本次同样本比较未出现更高 AUC 模型利润低于 Logistic 的直接反例。"
    )

    core_rows = []
    for model in ("Logistic Regression", "LightGBM", "Final LightGBM"):
        row = maxima.loc[model]
        core_rows.append(
            f"| {model} | {metric_lookup.loc[model, 'roc_auc']:.6f} | {metric_lookup.loc[model, 'ks']:.6f} | "
            f"{row.target_rejection_rate:.0%} | {row.approval_rate:.2%} | {row.total_realized_backtest_profit / 1e8:.4f} |"
        )
    core_table = "\n".join(core_rows)

    report = f"""# AUC 与相同通过率利润比较结果

> 课题：《为什么 AUC 更高的信用模型，不一定能带来更高利润？——从信用风险排序、审批阈值到策略收益模拟》

## A. 数据和模型口径

本分析只读取三份已保存的固定验证集预测，不训练或重新拟合模型。Logistic Regression 与 LightGBM 均为 Application-only，可用于算法层比较；Final LightGBM 额外使用 Bureau 和 Installments，不能把其全部指标变化归因于算法。

`total_realized_backtest_profit` 使用验证集历史 TARGET 和模拟经济参数计算；`total_expected_simulated_profit` 使用同一验证集风险十分位经验坏账率。两者都不是金融机构真实财务利润。

## B. 数据一致性校验

- 三份预测均为 61,503 行、61,503 个唯一 `SK_ID_CURR`，`DATA_SPLIT` 仅含 `valid`。
- 三份预测的客户集合和 TARGET 完全一致；没有重复客户。
- 每份预测均与 `application_train` 的 `AMT_CREDIT`、`AMT_ANNUITY` 一对一合并，TARGET 一致。
- 三个模型均满足 AUC > 0.5、坏样本平均分高于好样本、D10 坏账率高于 D1，因此高分方向为高违约风险。
- `BASE_ASSUMPTIONS` 与 `profit_assumptions.csv` 的参数名、值和单位逐项一致。
- Final LightGBM 重算曲线与原 `approval_profit_curve.csv` 对账通过。

完整校验证据见 `outputs/tables/micro_topic_data_validation.csv`。

## C. 三张图的结果

1. 图 1 显示在相同 Application 特征范围下，LightGBM 的 AUC 和 KS 均高于 Logistic。
2. 图 2 显示 Final LightGBM 的模拟历史标签回测利润随通过率变化并非单调；拒绝过少保留较多高风险损失，拒绝过多则损失业务规模。
3. 图 3 在完全相同目标拒绝率下比较三个模型，隔离了阈值网格差异，但 Final LightGBM 仍包含额外特征。

## D. 相同特征范围下的模型比较

- Logistic Regression：AUC {metric_lookup.loc['Logistic Regression', 'roc_auc']:.6f}，KS {metric_lookup.loc['Logistic Regression', 'ks']:.6f}。
- Application-only LightGBM：AUC {metric_lookup.loc['LightGBM', 'roc_auc']:.6f}，KS {metric_lookup.loc['LightGBM', 'ks']:.6f}。
- LightGBM 相对 Logistic：AUC +{same_scope_auc_delta:.6f}，KS +{same_scope_ks_delta:.6f}。
- Application-only LightGBM 的模拟历史标签回测利润高于 Logistic 的目标拒绝率：{format_rate_list(app_higher)}；低于 Logistic 的目标拒绝率：{format_rate_list(app_lower)}。

## E. 相同通过率下的利润比较

由于三个模型使用相同客户数和相同目标拒绝率，实际通过率和获批数量逐网格一致。各模型模拟历史标签回测利润峰值如下：

| 模型 | AUC | KS | 峰值目标拒绝率 | 峰值通过率 | 峰值利润（亿元模拟货币单位） |
|---|---:|---:|---:|---:|---:|
{core_table}

- Final LightGBM 相对 Logistic 的利润更高网格：{format_rate_list(final_higher)}；更低网格：{format_rate_list(final_lower)}。
- 最明确的同特征范围反例位于 {app_min_row.target_rejection_rate:.0%} 目标拒绝率：Application-only LightGBM 的 AUC 更高，但模拟历史标签回测利润相对 Logistic 为 {app_min_row.lightgbm_app_realized_profit_diff_vs_logistic:,.0f}，差异较小，应视为单一验证集上的教学证据而非稳定因果结论。
- 逐拒绝率的利润、获批坏账率、坏客捕获率和好客误拒率差异见 `outputs/tables/micro_topic_model_profit_differences.csv`。

## F. AUC 与利润关系的解释

AUC 是对所有好坏客户对的全局排序概率，利润则由某个审批阈值附近的局部排序、客户授信金额、历史标签以及利率/LGD/成本假设共同决定。因此：

- AUC 提升不保证每个阈值的客户集合都更赚钱；
- 同一模型也会因阈值不同出现不同利润，且利润峰值通常不是最低风险点；
- 高风险客户的金额分布会影响利润，AUC 本身不使用 `AMT_CREDIT`；
- 模拟参数变化可能改变利润最优点，但不会改变已经计算的 AUC。

## G. 结果是否支持原课题标题

{title_support}

无论是否出现直接反例，图 2 都清楚证明“模型排序更好”与“阈值选择带来的利润最大化”是两个不同问题。标题应被解释为方法论命题，而不是声称 AUC 与利润负相关。

## H. 局限性

1. 策略选择和策略评价使用同一固定验证集，存在策略选择偏差。
2. expected profit 的风险分组坏账率来自同一验证集，存在同样本乐观偏差。
3. `PRED_DEFAULT` 未进行概率校准，主要是风险排序分数，不是正式 PD。
4. 所有利率、LGD 和成本均为模拟假设。
5. Final LightGBM 包含额外 Bureau 和 Installments 特征，不能与 Application-only 模型进行纯算法归因。
6. 结果属于教学性质的离线回测，不代表真实金融机构利润。
7. 不得根据单一验证集结果宣称因果关系或生产环境效果。
8. 利润模型未覆盖期限、提前还款、回收时点、贴现、资本占用、税费和运营容量。

## I. 可用于面试的五条结论

1. 我用同一批 61,503 个固定验证客户、相同拒绝率网格和相同经济假设完成了模型利润的可比后处理。
2. 在相同 Application 特征下，LightGBM 的 AUC/KS 均高于 Logistic，但利润仍必须在具体阈值下计算。
3. AUC 不使用客户金额或成本信息；利润由排序、阈值、金额和经济参数共同决定。
4. Final LightGBM 的增益包含额外 Bureau/Installments 信息，不能全部归因于模型算法。
5. 所有利润结果是验证集历史标签与模拟参数的教学回测，必须同时披露策略选择偏差和同样本 PD 偏差。

## J. 新增文件列表

- `scripts/micro_topic_auc_profit_comparison.py`
- `outputs/tables/micro_topic_model_profit_comparison.csv`
- `outputs/tables/micro_topic_model_profit_differences.csv`
- `outputs/tables/micro_topic_data_validation.csv`
- `outputs/figures/micro_topic_figure_1_model_metrics.png`
- `outputs/figures/micro_topic_figure_2_threshold_profit.png`
- `outputs/figures/micro_topic_figure_3_model_profit_comparison.png`
- `reports/micro_topic_auc_profit_results.md`
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    """Validate inputs, build model curves, figures and the result report."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    validation_rows: list[dict[str, object]] = []
    predictions = load_and_validate_predictions(validation_rows)
    validate_assumptions(validation_rows)
    application_amounts = validate_application_merge(validation_rows, predictions)
    save_and_require_checks(validation_rows)

    comparison, metrics = build_model_curves(validation_rows, predictions, application_amounts)
    reconcile_final_curve(validation_rows, comparison)

    expected_output_rows = len(MODEL_SPECS) * len(REJECT_RATES)
    add_check(validation_rows, "output_structure", "comparison_row_count", len(comparison), expected_output_rows, len(comparison) == expected_output_rows)
    duplicate_model_rate = int(comparison.duplicated(["model", "target_rejection_rate"]).sum())
    add_check(validation_rows, "output_structure", "duplicate_model_rejection_rate_rows", duplicate_model_rate, 0, duplicate_model_rate == 0)
    for model, group in comparison.groupby("model", sort=False):
        actual_grid = sorted(group["target_rejection_rate"].astype(float).tolist())
        expected_grid = sorted(REJECT_RATES)
        grid_ok = bool(np.allclose(actual_grid, expected_grid, rtol=0.0, atol=1e-12))
        add_check(validation_rows, "output_structure", "target_rejection_rate_grid", actual_grid, expected_grid, grid_ok, model=str(model))
    counts_identical = bool(comparison.groupby("target_rejection_rate")["approved_count"].nunique().eq(1).all())
    add_check(validation_rows, "output_structure", "approved_counts_identical_across_models", counts_identical, True, counts_identical)
    save_and_require_checks(validation_rows)

    differences = build_differences(comparison)
    comparison.to_csv(COMPARISON_PATH, index=False)
    differences.to_csv(DIFFERENCES_PATH, index=False)

    configure_plot_style()
    save_figure_1(metrics)
    save_figure_2(comparison)
    save_figure_3(comparison)
    write_report(comparison, differences, metrics)

    print("Data validation: PASS")
    print(f"Comparison rows: {len(comparison)}")
    print(f"Difference rows: {len(differences)}")
    for path in (
        COMPARISON_PATH,
        DIFFERENCES_PATH,
        VALIDATION_PATH,
        FIGURE_1_PATH,
        FIGURE_2_PATH,
        FIGURE_3_PATH,
        REPORT_PATH,
    ):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
