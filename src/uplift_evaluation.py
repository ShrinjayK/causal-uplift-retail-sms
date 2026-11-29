import numpy as np
import pandas as pd

from sklift.metrics import qini_auc_score, uplift_auc_score


def calculate_uplift_curve(
    data: pd.DataFrame,
    score_column: str,
) -> pd.DataFrame:
    """Calculate cumulative subgroup uplift and incremental conversions."""

    ranked = (
        data.sort_values(score_column, ascending=False)
        .reset_index(drop=True)
        .copy()
    )

    treated = ranked["treatment"] == 1
    control = ranked["treatment"] == 0
    converted = ranked["outcome"] == 1

    ranked["cumulative_treated"] = treated.cumsum()
    ranked["cumulative_control"] = control.cumsum()

    ranked["cumulative_treated_conversions"] = (
        (treated & converted).cumsum()
    )
    ranked["cumulative_control_conversions"] = (
        (control & converted).cumsum()
    )

    treated_rate = (
        ranked["cumulative_treated_conversions"]
        / ranked["cumulative_treated"].replace(0, np.nan)
    )

    control_rate = (
        ranked["cumulative_control_conversions"]
        / ranked["cumulative_control"].replace(0, np.nan)
    )

    ranked["observed_uplift"] = treated_rate - control_rate

    ranked["cumulative_incremental_conversions"] = (
        (np.arange(1, len(ranked) + 1))
        * ranked["observed_uplift"]
    )

    ranked["fraction_targeted"] = (
        np.arange(1, len(ranked) + 1) / len(ranked)
    )

    return ranked


def calculate_curve_metrics(curve: pd.DataFrame) -> dict:
    """Calculate custom policy-oriented AUUC and Qini area."""

    valid_curve = curve.dropna(
        subset=["cumulative_incremental_conversions"]
    )

    x = valid_curve["fraction_targeted"].to_numpy()
    y = valid_curve["cumulative_incremental_conversions"].to_numpy()

    x = np.insert(x, 0, 0.0)
    y = np.insert(y, 0, 0.0)

    auuc = np.trapezoid(y, x)
    random_area = 0.5 * y[-1]
    qini_area = auuc - random_area

    return {
        "AUUC": auuc,
        "Random baseline area": random_area,
        "Qini area": qini_area,
    }


def calculate_standard_uplift_metrics(
    data: pd.DataFrame,
    score_column: str,
) -> dict:
    """Calculate independent scikit-uplift ranking metrics."""

    return {
        "Qini AUC": qini_auc_score(
            data["outcome"],
            data[score_column],
            data["treatment"],
        ),
        "Uplift AUC": uplift_auc_score(
            data["outcome"],
            data[score_column],
            data["treatment"],
        ),
    }


def calculate_decile_uplift(
    data: pd.DataFrame,
    score_column: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Calculate observed treatment-control uplift by score decile."""

    ranked = (
        data.sort_values(score_column, ascending=False)
        .reset_index(drop=True)
        .copy()
    )

    ranked["decile"] = (
        pd.qcut(
            ranked.index,
            q=n_bins,
            labels=False,
        )
        + 1
    )

    return (
        ranked.groupby("decile", observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "customers": len(group),
                    "treated_customers": (group["treatment"] == 1).sum(),
                    "control_customers": (group["treatment"] == 0).sum(),
                    "treatment_conversion_rate": group.loc[
                        group["treatment"] == 1, "outcome"
                    ].mean(),
                    "control_conversion_rate": group.loc[
                        group["treatment"] == 0, "outcome"
                    ].mean(),
                    "observed_uplift": (
                        group.loc[group["treatment"] == 1, "outcome"].mean()
                        - group.loc[group["treatment"] == 0, "outcome"].mean()
                    ),
                }
            )
        )
        .reset_index()
    )
