"""Deterministic rejection-rate simulations and strategy selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .segmentation import safe_divide


DEFAULT_REJECT_RATES = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)


def _high_risk_rank(segmented: pd.DataFrame) -> pd.DataFrame:
    """Sort high-to-low risk with customer ID as deterministic tie-breaker."""
    ranked = segmented.sort_values(
        ["PRED_DEFAULT", "SK_ID_CURR"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["rejection_rank"] = np.arange(1, len(ranked) + 1, dtype="int64")
    return ranked


def simulate_approval_cutoffs(
    segmented: pd.DataFrame,
    reject_rates: Sequence[float] = DEFAULT_REJECT_RATES,
) -> pd.DataFrame:
    """Simulate exact top-risk rejection counts for candidate rejection shares."""
    ranked = _high_risk_rank(segmented)
    customer_count = len(ranked)
    total_bad = int(ranked["TARGET"].sum())
    total_good = customer_count - total_bad
    portfolio_bad_rate = total_bad / customer_count
    rows = []
    for reject_rate in reject_rates:
        if not 0 <= reject_rate < 1:
            raise ValueError("Candidate rejection rates must lie in [0, 1).")
        rejected_count = int(np.floor(float(reject_rate) * customer_count + 0.5))
        rejected = ranked.iloc[:rejected_count]
        approved = ranked.iloc[rejected_count:]
        approved_count = len(approved)
        rejected_bad = int(rejected["TARGET"].sum())
        rejected_good = rejected_count - rejected_bad
        approved_bad = total_bad - rejected_bad
        approved_good = total_good - rejected_good
        approved_bad_rate = safe_divide(approved_bad, approved_count)
        rejected_bad_rate = safe_divide(rejected_bad, rejected_count)
        bad_capture_rate = safe_divide(rejected_bad, total_bad)
        good_rejection_rate = safe_divide(rejected_good, total_good)
        bad_miss_rate = safe_divide(approved_bad, total_bad)
        score_cutoff = (
            float(rejected.iloc[-1]["PRED_DEFAULT"]) if rejected_count else float("nan")
        )
        rows.append(
            {
                "reject_rate_target": float(reject_rate),
                "approval_rate": approved_count / customer_count,
                "rejection_rate_actual": rejected_count / customer_count,
                "score_cutoff": score_cutoff,
                "approved_count": approved_count,
                "rejected_count": rejected_count,
                "approved_good_count": approved_good,
                "approved_bad_count": approved_bad,
                "rejected_good_count": rejected_good,
                "rejected_bad_count": rejected_bad,
                "approved_bad_rate": approved_bad_rate,
                "rejected_bad_rate": rejected_bad_rate,
                "portfolio_bad_rate": portfolio_bad_rate,
                "bad_capture_rate": bad_capture_rate,
                "good_rejection_rate": good_rejection_rate,
                "bad_miss_rate": bad_miss_rate,
                "approval_good_rate": safe_divide(approved_good, approved_count),
                "relative_bad_rate_reduction": 1.0 - safe_divide(approved_bad_rate, portfolio_bad_rate),
                "ks_at_cutoff": bad_capture_rate - good_rejection_rate,
                "precision_rejected_as_bad": safe_divide(rejected_bad, rejected_count),
                "recall_rejected_bad": bad_capture_rate,
                "balance_score": bad_capture_rate - good_rejection_rate,
            }
        )
    result = pd.DataFrame.from_records(rows)
    if np.isinf(result.select_dtypes(include=[np.number]).to_numpy()).any():
        raise ValueError("Approval cutoff analysis contains infinity.")
    return result


def select_approval_strategies(cutoffs: pd.DataFrame) -> pd.DataFrame:
    """Select No Rejection, Lenient, Balanced and Strict via fixed rules."""
    no_rejection = cutoffs.loc[cutoffs["rejected_count"].eq(0)]
    lenient = cutoffs.loc[cutoffs["approval_rate"].ge(0.85)]
    balanced = cutoffs.loc[cutoffs["approval_rate"].between(0.70, 0.85, inclusive="both")]
    strict = cutoffs.loc[cutoffs["approval_rate"].between(0.50, 0.70, inclusive="both")]
    if any(frame.empty for frame in (no_rejection, lenient, balanced, strict)):
        raise ValueError("At least one strategy selection range has no candidates.")

    selected = [
        (
            "No Rejection",
            "Portfolio baseline with all customers approved",
            no_rejection.sort_values(["approval_rate"], ascending=[False]).iloc[0],
            "Select the 0% rejection candidate",
            "Highest approval; no bad-customer interception",
        ),
        (
            "Lenient",
            "Maintain at least 85% approval while maximizing bad capture",
            lenient.sort_values(
                ["bad_capture_rate", "approval_rate", "rejection_rate_actual"],
                ascending=[False, False, True],
                kind="mergesort",
            ).iloc[0],
            "Among approval_rate >= 85%, maximize bad_capture_rate; ties prefer higher approval, then higher bad capture",
            "High approval with limited risk reduction",
        ),
        (
            "Balanced",
            "Balance bad-customer capture against good-customer rejection",
            balanced.sort_values(
                ["balance_score", "approval_rate", "bad_capture_rate"],
                ascending=[False, False, False],
                kind="mergesort",
            ).iloc[0],
            "Within 70%-85% approval, maximize bad_capture_rate - good_rejection_rate; ties prefer higher approval, then higher bad capture",
            "Moderate approval sacrifice for stronger risk reduction",
        ),
        (
            "Strict",
            "Minimize approved bad rate while retaining 50%-70% approval",
            strict.sort_values(
                ["approved_bad_rate", "approval_rate", "bad_capture_rate"],
                ascending=[True, False, False],
                kind="mergesort",
            ).iloc[0],
            "Within 50%-70% approval, minimize approved_bad_rate; ties prefer higher approval, then higher bad capture",
            "Largest risk reduction with the most good-customer rejection",
        ),
    ]
    records = []
    for name, objective, row, rule, tradeoff in selected:
        record = row.to_dict()
        record.update(
            {
                "strategy_name": name,
                "strategy_objective": objective,
                "selection_rule": rule,
                "main_tradeoff": tradeoff,
            }
        )
        records.append(record)
    output_columns = [
        "strategy_name", "strategy_objective", "reject_rate_target",
        "approval_rate", "score_cutoff", "approved_count", "rejected_count",
        "approved_bad_rate", "rejected_bad_rate", "bad_capture_rate",
        "good_rejection_rate", "bad_miss_rate", "relative_bad_rate_reduction",
        "precision_rejected_as_bad", "recall_rejected_bad", "selection_rule",
        "main_tradeoff",
    ]
    return pd.DataFrame.from_records(records).loc[:, output_columns]


def build_strategy_customer_results(
    segmented: pd.DataFrame,
    strategies: pd.DataFrame,
) -> pd.DataFrame:
    """Apply nested deterministic decisions for Lenient, Balanced and Strict."""
    ranked = _high_risk_rank(segmented)
    counts = strategies.set_index("strategy_name")["rejected_count"].astype(int)
    for name in ("Lenient", "Balanced", "Strict"):
        ranked[f"{name.lower()}_decision"] = np.where(
            ranked["rejection_rank"].le(counts[name]), "REJECT", "APPROVE"
        )
    output = ranked.loc[
        :,
        [
            "SK_ID_CURR", "TARGET", "PRED_DEFAULT", "risk_decile", "risk_grade",
            "lenient_decision", "balanced_decision", "strict_decision",
        ],
    ].sort_values("SK_ID_CURR", ignore_index=True)
    if output["SK_ID_CURR"].duplicated().any() or len(output) != len(segmented):
        raise ValueError("Customer strategy results lost or duplicated customers.")
    lenient_reject = output["lenient_decision"].eq("REJECT")
    balanced_reject = output["balanced_decision"].eq("REJECT")
    strict_reject = output["strict_decision"].eq("REJECT")
    if (lenient_reject & ~balanced_reject).any() or (balanced_reject & ~strict_reject).any():
        raise ValueError("Strategy rejection sets are not nested.")
    return output
