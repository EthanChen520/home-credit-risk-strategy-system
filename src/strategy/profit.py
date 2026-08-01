"""Transparent, non-production profit simulation for frozen strategy outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
import pandas as pd


BASE_ASSUMPTIONS: dict[str, dict[str, Any]] = {
    "annual_interest_yield": {"value": 0.18, "unit": "rate", "description": "Annual interest yield applied to AMT_CREDIT"},
    "funding_cost_rate": {"value": 0.06, "unit": "rate", "description": "Annual funding cost applied to AMT_CREDIT"},
    "operating_cost_per_approved_loan": {"value": 500.0, "unit": "currency per approved loan", "description": "Operating cost incurred before loan disbursement"},
    "acquisition_cost_per_approved_loan": {"value": 300.0, "unit": "currency per approved loan", "description": "Acquisition cost incurred before loan disbursement"},
    "collection_cost_per_defaulted_loan": {"value": 1000.0, "unit": "currency per defaulted loan", "description": "Collection cost for a realized or expected default"},
    "lgd": {"value": 0.70, "unit": "rate", "description": "Loss given default applied to exposure at default"},
    "ead_factor": {"value": 1.00, "unit": "rate", "description": "Share of AMT_CREDIT assumed exposed at default"},
    "revenue_realization_factor_for_defaulted_loans": {"value": 0.25, "unit": "rate", "description": "Share of normal interest realized when a customer defaults"},
}


def safe_divide(numerator: float | int, denominator: float | int) -> float:
    """Return a finite scalar ratio or NaN when division is undefined."""
    if denominator == 0 or pd.isna(denominator):
        return float("nan")
    result = float(numerator) / float(denominator)
    return result if np.isfinite(result) else float("nan")


def assumption_table() -> pd.DataFrame:
    """Return the explicitly simulated base economic assumptions."""
    records = []
    for parameter, details in BASE_ASSUMPTIONS.items():
        records.append(
            {
                "parameter": parameter,
                "base_value": details["value"],
                "unit": details["unit"],
                "description": details["description"],
                "source_type": "Simulated assumption",
                "notes": "Portfolio-project scenario input; not Home Credit operating data",
            }
        )
    return pd.DataFrame.from_records(records)


def validate_and_merge_profit_inputs(
    strategy_customers: pd.DataFrame,
    application_amounts: pd.DataFrame,
) -> pd.DataFrame:
    """One-to-one merge frozen decisions with approved scope amount fields."""
    required_strategy = {
        "SK_ID_CURR", "TARGET", "PRED_DEFAULT", "risk_decile", "risk_grade",
        "lenient_decision", "balanced_decision", "strict_decision",
    }
    required_amounts = {"SK_ID_CURR", "TARGET", "AMT_CREDIT", "AMT_ANNUITY"}
    missing_strategy = sorted(required_strategy.difference(strategy_customers.columns))
    missing_amounts = sorted(required_amounts.difference(application_amounts.columns))
    if missing_strategy or missing_amounts:
        raise ValueError(
            f"Missing strategy columns: {missing_strategy}; missing amount columns: {missing_amounts}."
        )
    if len(strategy_customers) != 61_503 or strategy_customers["SK_ID_CURR"].duplicated().any():
        raise ValueError("Strategy customer input must contain 61,503 unique customers.")
    if application_amounts["SK_ID_CURR"].duplicated().any():
        raise ValueError("Application amount input must have unique SK_ID_CURR.")
    merged = strategy_customers.merge(
        application_amounts,
        on="SK_ID_CURR",
        how="left",
        suffixes=("_strategy", "_application"),
        validate="one_to_one",
    )
    if len(merged) != len(strategy_customers) or merged["SK_ID_CURR"].duplicated().any():
        raise ValueError("Amount merge changed strategy customer cardinality.")
    if merged["TARGET_application"].isna().any():
        raise ValueError("At least one strategy customer has no application amount record.")
    if not merged["TARGET_strategy"].equals(merged["TARGET_application"]):
        raise ValueError("TARGET differs between strategy result and application amount input.")
    if merged["AMT_CREDIT"].lt(0).any() or merged["AMT_ANNUITY"].dropna().lt(0).any():
        raise ValueError("AMT_CREDIT and AMT_ANNUITY must not be negative.")
    merged = merged.rename(columns={"TARGET_strategy": "TARGET"}).drop(columns="TARGET_application")
    return merged


def add_segment_pd(customers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map target-independent risk deciles to in-validation empirical bad rates."""
    if customers["risk_decile"].isna().any():
        raise ValueError("Every customer must have a risk decile.")
    decile_pd = (
        customers.groupby("risk_decile", observed=True)["TARGET"]
        .agg(segment_customer_count="size", segment_bad_count="sum", SEGMENT_PD="mean")
        .reset_index()
    )
    output = customers.merge(decile_pd[["risk_decile", "SEGMENT_PD"]], on="risk_decile", how="left", validate="many_to_one")
    if output["SEGMENT_PD"].isna().any() or not output["SEGMENT_PD"].between(0, 1).all():
        raise ValueError("SEGMENT_PD mapping is incomplete or outside [0, 1].")
    return output, decile_pd


def build_customer_profit_table(
    customers: pd.DataFrame,
    assumptions: Mapping[str, Mapping[str, Any]] = BASE_ASSUMPTIONS,
) -> pd.DataFrame:
    """Calculate realized and expected if-approved economics without score calibration."""
    output, _ = add_segment_pd(customers)
    value = lambda name: float(assumptions[name]["value"])
    interest_yield = value("annual_interest_yield")
    funding_rate = value("funding_cost_rate")
    operating_cost = value("operating_cost_per_approved_loan")
    acquisition_cost = value("acquisition_cost_per_approved_loan")
    collection_cost = value("collection_cost_per_defaulted_loan")
    lgd = value("lgd")
    ead_factor = value("ead_factor")
    revenue_factor = value("revenue_realization_factor_for_defaulted_loans")

    output["EAD"] = output["AMT_CREDIT"] * ead_factor
    output["GROSS_INTEREST_INCOME"] = output["AMT_CREDIT"] * interest_yield
    output["FUNDING_COST"] = output["AMT_CREDIT"] * funding_rate
    output["FIXED_BUSINESS_COST"] = operating_cost + acquisition_cost
    output["REALIZED_CREDIT_LOSS"] = output["TARGET"] * output["EAD"] * lgd
    output["EXPECTED_CREDIT_LOSS"] = output["SEGMENT_PD"] * output["EAD"] * lgd
    output["REALIZED_INTEREST_INCOME"] = output["GROSS_INTEREST_INCOME"] * (
        1.0 - output["TARGET"] * (1.0 - revenue_factor)
    )
    output["EXPECTED_INTEREST_INCOME"] = output["GROSS_INTEREST_INCOME"] * (
        1.0 - output["SEGMENT_PD"] * (1.0 - revenue_factor)
    )
    output["REALIZED_COLLECTION_COST"] = output["TARGET"] * collection_cost
    output["EXPECTED_COLLECTION_COST"] = output["SEGMENT_PD"] * collection_cost
    output["REALIZED_PROFIT_IF_APPROVED"] = (
        output["REALIZED_INTEREST_INCOME"]
        - output["FUNDING_COST"]
        - output["FIXED_BUSINESS_COST"]
        - output["REALIZED_CREDIT_LOSS"]
        - output["REALIZED_COLLECTION_COST"]
    )
    output["EXPECTED_PROFIT_IF_APPROVED"] = (
        output["EXPECTED_INTEREST_INCOME"]
        - output["FUNDING_COST"]
        - output["FIXED_BUSINESS_COST"]
        - output["EXPECTED_CREDIT_LOSS"]
        - output["EXPECTED_COLLECTION_COST"]
    )
    for strategy in ("lenient", "balanced", "strict"):
        approved = output[f"{strategy}_decision"].eq("APPROVE")
        output[f"{strategy}_realized_profit_contribution"] = output[
            "REALIZED_PROFIT_IF_APPROVED"
        ].where(approved, 0.0)
        output[f"{strategy}_expected_profit_contribution"] = output[
            "EXPECTED_PROFIT_IF_APPROVED"
        ].where(approved, 0.0)
    numeric = output.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy(dtype="float64", na_value=np.nan)).any():
        raise ValueError("Customer profit table contains infinity.")
    columns = [
        "SK_ID_CURR", "TARGET", "PRED_DEFAULT", "risk_decile", "risk_grade", "SEGMENT_PD",
        "AMT_CREDIT", "EAD", "GROSS_INTEREST_INCOME", "FUNDING_COST", "FIXED_BUSINESS_COST",
        "REALIZED_CREDIT_LOSS", "EXPECTED_CREDIT_LOSS", "REALIZED_INTEREST_INCOME",
        "EXPECTED_INTEREST_INCOME", "REALIZED_COLLECTION_COST", "EXPECTED_COLLECTION_COST",
        "REALIZED_PROFIT_IF_APPROVED", "EXPECTED_PROFIT_IF_APPROVED", "lenient_decision",
        "balanced_decision", "strict_decision", "lenient_realized_profit_contribution",
        "lenient_expected_profit_contribution", "balanced_realized_profit_contribution",
        "balanced_expected_profit_contribution", "strict_realized_profit_contribution",
        "strict_expected_profit_contribution",
    ]
    return output.loc[:, columns]


def _aggregate_approved(
    customers: pd.DataFrame,
    approved: pd.Series,
) -> dict[str, float | int]:
    """Aggregate zero-contribution rejected customers for one approval rule."""
    mask = approved.astype(bool)
    approved_data = customers.loc[mask]
    count = len(approved_data)
    credit = float(approved_data["AMT_CREDIT"].sum())
    realized_interest = float(approved_data["REALIZED_INTEREST_INCOME"].sum())
    expected_interest = float(approved_data["EXPECTED_INTEREST_INCOME"].sum())
    realized_profit = float(approved_data["REALIZED_PROFIT_IF_APPROVED"].sum())
    expected_profit = float(approved_data["EXPECTED_PROFIT_IF_APPROVED"].sum())
    return {
        "approved_count": count,
        "approved_credit_amount": credit,
        "average_approved_credit": safe_divide(credit, count),
        "total_realized_interest_income": realized_interest,
        "total_expected_interest_income": expected_interest,
        "total_funding_cost": float(approved_data["FUNDING_COST"].sum()),
        "total_fixed_business_cost": float(approved_data["FIXED_BUSINESS_COST"].sum()),
        "total_realized_credit_loss": float(approved_data["REALIZED_CREDIT_LOSS"].sum()),
        "total_expected_credit_loss": float(approved_data["EXPECTED_CREDIT_LOSS"].sum()),
        "total_realized_collection_cost": float(approved_data["REALIZED_COLLECTION_COST"].sum()),
        "total_expected_collection_cost": float(approved_data["EXPECTED_COLLECTION_COST"].sum()),
        "total_realized_profit": realized_profit,
        "total_expected_profit": expected_profit,
        "realized_profit_per_approved_customer": safe_divide(realized_profit, count),
        "expected_profit_per_approved_customer": safe_divide(expected_profit, count),
        "realized_profit_margin": safe_divide(realized_profit, realized_interest),
        "expected_profit_margin": safe_divide(expected_profit, expected_interest),
        "expected_return_on_credit": safe_divide(expected_profit, credit),
        "realized_return_on_credit": safe_divide(realized_profit, credit),
    }


def build_approval_profit_curve(
    customers: pd.DataFrame,
    cutoff_analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Apply fixed stable high-risk rejection counts to customer economics."""
    ranked = customers.sort_values(
        ["PRED_DEFAULT", "SK_ID_CURR"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    total = len(ranked)
    rows = []
    for cutoff in cutoff_analysis.itertuples(index=False):
        rejected_count = int(cutoff.rejected_count)
        approved = pd.Series(np.arange(total) >= rejected_count, index=ranked.index)
        aggregate = _aggregate_approved(ranked, approved)
        if aggregate["approved_count"] != int(cutoff.approved_count):
            raise ValueError("Profit curve approval count does not match cutoff analysis.")
        rows.append(
            {
                "reject_rate_target": cutoff.reject_rate_target,
                "approval_rate": cutoff.approval_rate,
                "approved_count": aggregate["approved_count"],
                "rejected_count": rejected_count,
                "approved_credit_amount": aggregate["approved_credit_amount"],
                "average_approved_credit": aggregate["average_approved_credit"],
                "approved_bad_rate": cutoff.approved_bad_rate,
                "bad_capture_rate": cutoff.bad_capture_rate,
                "good_rejection_rate": cutoff.good_rejection_rate,
                **{key: value for key, value in aggregate.items() if key not in {"approved_count", "approved_credit_amount", "average_approved_credit"}},
            }
        )
    output = pd.DataFrame.from_records(rows)
    if np.isinf(output.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Approval profit curve contains infinity.")
    return output


def build_strategy_profit_comparison(
    profit_curve: pd.DataFrame,
    strategy_comparison: pd.DataFrame,
    customer_count: int,
    total_good_count: int,
) -> pd.DataFrame:
    """Join frozen strategy choices to the matching profit-curve outcomes."""
    rows = []
    baseline: dict[str, Any] | None = None
    for strategy in strategy_comparison.itertuples(index=False):
        match = profit_curve.loc[
            profit_curve["approved_count"].eq(int(strategy.approved_count))
        ]
        if len(match) != 1:
            raise ValueError(f"Could not uniquely match profit curve for {strategy.strategy_name}.")
        curve = match.iloc[0]
        record = {
            "strategy_name": strategy.strategy_name,
            "approval_rate": curve.approval_rate,
            "approved_count": int(curve.approved_count),
            "approved_credit_amount": curve.approved_credit_amount,
            "approved_bad_rate": curve.approved_bad_rate,
            "bad_capture_rate": curve.bad_capture_rate,
            "good_rejection_rate": curve.good_rejection_rate,
            "total_realized_profit": curve.total_realized_profit,
            "total_expected_profit": curve.total_expected_profit,
            "realized_profit_per_customer": safe_divide(curve.total_realized_profit, customer_count),
            "expected_profit_per_customer": safe_divide(curve.total_expected_profit, customer_count),
            "realized_profit_per_approved_customer": curve.realized_profit_per_approved_customer,
            "expected_profit_per_approved_customer": curve.expected_profit_per_approved_customer,
            "realized_return_on_credit": curve.realized_return_on_credit,
            "expected_return_on_credit": curve.expected_return_on_credit,
            "expected_credit_loss": curve.total_expected_credit_loss,
            "foregone_good_customer_count": int(
                round(float(strategy.good_rejection_rate) * total_good_count)
            ),
            "main_tradeoff": strategy.main_tradeoff,
        }
        if strategy.strategy_name == "No Rejection":
            baseline = record
        rows.append(record)
    if baseline is None:
        raise ValueError("No Rejection strategy is required for comparisons.")
    for record in rows:
        record["realized_profit_change_vs_no_rejection"] = record["total_realized_profit"] - baseline["total_realized_profit"]
        record["expected_profit_change_vs_no_rejection"] = record["total_expected_profit"] - baseline["total_expected_profit"]
        record["expected_credit_loss_reduction"] = baseline["expected_credit_loss"] - record["expected_credit_loss"]
        record["expected_credit_loss_reduction_rate"] = safe_divide(record["expected_credit_loss_reduction"], baseline["expected_credit_loss"])
    columns = [
        "strategy_name", "approval_rate", "approved_count", "approved_credit_amount",
        "approved_bad_rate", "bad_capture_rate", "good_rejection_rate",
        "total_realized_profit", "total_expected_profit", "realized_profit_per_customer",
        "expected_profit_per_customer", "realized_profit_per_approved_customer",
        "expected_profit_per_approved_customer", "realized_return_on_credit",
        "expected_return_on_credit", "realized_profit_change_vs_no_rejection",
        "expected_profit_change_vs_no_rejection", "expected_credit_loss_reduction",
        "expected_credit_loss_reduction_rate", "foregone_good_customer_count", "main_tradeoff",
    ]
    return pd.DataFrame.from_records(rows).loc[:, columns]


def build_profit_sensitivity(
    customers: pd.DataFrame,
    strategy_comparison: pd.DataFrame,
    *,
    lgds: Sequence[float] = (0.50, 0.70, 0.90),
    interest_yields: Sequence[float] = (0.12, 0.18, 0.24),
    funding_cost_rates: Sequence[float] = (0.04, 0.06, 0.10),
) -> pd.DataFrame:
    """Evaluate fixed approval sets across all requested economic scenarios."""
    strategy_masks = {"No Rejection": pd.Series(True, index=customers.index)}
    for strategy in ("Lenient", "Balanced", "Strict"):
        column = f"{strategy.lower()}_decision"
        strategy_masks[strategy] = customers[column].eq("APPROVE")
    selected_names = strategy_comparison["strategy_name"].tolist()
    if set(selected_names) != set(strategy_masks):
        raise ValueError("Sensitivity strategies do not match frozen strategy results.")
    value = lambda name: float(BASE_ASSUMPTIONS[name]["value"])
    fixed_cost = value("operating_cost_per_approved_loan") + value("acquisition_cost_per_approved_loan")
    ead = customers["AMT_CREDIT"] * value("ead_factor")
    pd_segment = customers["SEGMENT_PD"]
    revenue_factor = value("revenue_realization_factor_for_defaulted_loans")
    collection_cost = value("collection_cost_per_defaulted_loan")
    rows = []
    scenario_number = 0
    for lgd, interest_yield, funding_cost_rate in product(lgds, interest_yields, funding_cost_rates):
        scenario_number += 1
        scenario_id = f"S{scenario_number:02d}_LGD{int(lgd*100)}_Y{int(interest_yield*100)}_F{int(funding_cost_rate*100)}"
        gross_interest = customers["AMT_CREDIT"] * interest_yield
        expected_interest = gross_interest * (1.0 - pd_segment * (1.0 - revenue_factor))
        expected_loss = pd_segment * ead * lgd
        expected_collection = pd_segment * collection_cost
        expected_profit = expected_interest - customers["AMT_CREDIT"] * funding_cost_rate - fixed_cost - expected_loss - expected_collection
        for name in selected_names:
            approved = strategy_masks[name]
            approved_count = int(approved.sum())
            approved_credit = float(customers.loc[approved, "AMT_CREDIT"].sum())
            total_expected_profit = float(expected_profit.loc[approved].sum())
            total_expected_loss = float(expected_loss.loc[approved].sum())
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "lgd": lgd,
                    "interest_yield": interest_yield,
                    "funding_cost_rate": funding_cost_rate,
                    "strategy_name": name,
                    "approval_rate": approved_count / len(customers),
                    "total_expected_profit": total_expected_profit,
                    "expected_profit_per_approved_customer": safe_divide(total_expected_profit, approved_count),
                    "expected_return_on_credit": safe_divide(total_expected_profit, approved_credit),
                    "expected_credit_loss": total_expected_loss,
                }
            )
    output = pd.DataFrame.from_records(rows)
    output["best_total_profit_flag"] = output.groupby("scenario_id")["total_expected_profit"].transform("max").eq(output["total_expected_profit"])
    output["best_return_on_credit_flag"] = output.groupby("scenario_id")["expected_return_on_credit"].transform("max").eq(output["expected_return_on_credit"])
    expected_scenarios = len(lgds) * len(interest_yields) * len(funding_cost_rates)
    if output["scenario_id"].nunique() != expected_scenarios or output.groupby("scenario_id").size().ne(4).any():
        raise ValueError("Sensitivity analysis does not contain every scenario and strategy.")
    return output
