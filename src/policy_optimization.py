
import numpy as np
import pandas as pd

from src.config import (
    SMS_COST_PER_CUSTOMER,
    NET_CONTRIBUTION_PER_INCREMENTAL_CONVERSION,
)


def evaluate_targeting_policy(
    data: pd.DataFrame,
    score_column: str,
    targeting_fractions: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate targeting policies at different score cutoffs."""

    if targeting_fractions is None:
        targeting_fractions = [
            0.10, 0.20, 0.30, 0.40, 0.50,
            0.60, 0.70, 0.80, 0.90, 1.00,
        ]

    ranked = data.sort_values(
        score_column,
        ascending=False,
    ).reset_index(drop=True)

    total_customers = len(ranked)
    results = []

    for fraction in targeting_fractions:
        n_targeted = int(total_customers * fraction)
        targeted = ranked.iloc[:n_targeted]

        treatment_group = targeted[targeted["treatment"] == 1]
        control_group = targeted[targeted["treatment"] == 0]

        treatment_rate = treatment_group["outcome"].mean()
        control_rate = control_group["outcome"].mean()

        uplift = treatment_rate - control_rate
        incremental_conversions = n_targeted * uplift

        results.append({
            "targeting_fraction": fraction,
            "customers_targeted": n_targeted,
            "treatment_conversion_rate": treatment_rate,
            "control_conversion_rate": control_rate,
            "observed_uplift": uplift,
            "estimated_incremental_conversions": incremental_conversions,
            "customers_not_targeted": total_customers - n_targeted,
            "sms_volume_reduction": 1 - fraction,
        })

    return pd.DataFrame(results)


def calculate_policy_economics(
    policy_results: pd.DataFrame,
    sms_cost_per_customer: float = SMS_COST_PER_CUSTOMER,
    contribution_per_incremental_conversion: float = (
        NET_CONTRIBUTION_PER_INCREMENTAL_CONVERSION
    ),
) -> pd.DataFrame:
    """Estimate net contribution under explicit economic assumptions."""

    results = policy_results.copy()

    results["expected_treatment_conversions"] = (
        results["customers_targeted"]
        * results["treatment_conversion_rate"]
    )

    results["sms_campaign_cost"] = (
        results["customers_targeted"] * sms_cost_per_customer
    )

    results["incremental_contribution"] = (
        results["estimated_incremental_conversions"]
        * contribution_per_incremental_conversion
    )

    results["incremental_net_contribution"] = (
        results["incremental_contribution"]
        - results["sms_campaign_cost"]
    )

    results["break_even_contribution_per_incremental_conversion"] = (
        results["sms_campaign_cost"]
        / results["estimated_incremental_conversions"].replace(0, np.nan)
    )

    return results


def bootstrap_policy_effect(
    data: pd.DataFrame,
    score_column: str,
    targeting_fraction: float = 0.30,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> np.ndarray:
    """Bootstrap the validation-sample policy effect.

    Resamples customer rows and reranks the existing uplift scores.
    This does not capture model-training uncertainty.
    """

    rng = np.random.default_rng(random_state)
    n_customers = len(data)
    n_targeted = int(n_customers * targeting_fraction)

    estimates = []

    for _ in range(n_bootstrap):
        sample_indices = rng.integers(
            0,
            n_customers,
            size=n_customers,
        )

        sample = data.iloc[sample_indices].copy()

        ranked = sample.sort_values(
            score_column,
            ascending=False,
        )

        targeted = ranked.iloc[:n_targeted]

        treatment_group = targeted[targeted["treatment"] == 1]
        control_group = targeted[targeted["treatment"] == 0]

        if treatment_group.empty or control_group.empty:
            continue

        uplift = (
            treatment_group["outcome"].mean()
            - control_group["outcome"].mean()
        )

        estimates.append(n_targeted * uplift)

    return np.asarray(estimates)


def summarize_bootstrap(
    bootstrap_estimates: np.ndarray,
) -> dict:
    """Summarize bootstrap estimates and percentile confidence interval."""

    if len(bootstrap_estimates) == 0:
        raise ValueError("No valid bootstrap estimates were generated.")

    return {
        "bootstrap_mean": float(np.mean(bootstrap_estimates)),
        "ci_lower": float(np.percentile(bootstrap_estimates, 2.5)),
        "ci_upper": float(np.percentile(bootstrap_estimates, 97.5)),
        "bootstrap_replicates": int(len(bootstrap_estimates)),
    }
