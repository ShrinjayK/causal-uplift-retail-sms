import numpy as np
from scipy import stats


def calculate_experiment_effect(group_summary):
    """Calculate the treatment effect and statistical significance."""

    if hasattr(group_summary, "toPandas"):
        summary = group_summary.toPandas()
    else:
        summary = group_summary.copy()

    control_rows = summary.loc[summary["treatment_flg"] == 0]
    treatment_rows = summary.loc[summary["treatment_flg"] == 1]

    if control_rows.empty or treatment_rows.empty:
        raise ValueError("Both control and treatment groups must be present.")

    control = control_rows.iloc[0]
    treatment = treatment_rows.iloc[0]

    n_control = int(control["customers"])
    n_treatment = int(treatment["customers"])
    p_control = float(control["conversion_rate"])
    p_treatment = float(treatment["conversion_rate"])

    ate = p_treatment - p_control

    se_ate = np.sqrt(
        p_control * (1 - p_control) / n_control
        + p_treatment * (1 - p_treatment) / n_treatment
    )

    z_critical = stats.norm.ppf(0.975)
    ci_lower = ate - z_critical * se_ate
    ci_upper = ate + z_critical * se_ate

    pooled_rate = (
        control["conversions"] + treatment["conversions"]
    ) / (n_control + n_treatment)

    se_pooled = np.sqrt(
        pooled_rate * (1 - pooled_rate)
        * (1 / n_control + 1 / n_treatment)
    )

    z_statistic = ate / se_pooled
    p_value = 2 * stats.norm.sf(abs(z_statistic))

    relative_lift = ate / p_control if p_control != 0 else np.nan

    return {
        "control_conversion_rate": p_control,
        "treatment_conversion_rate": p_treatment,
        "absolute_lift": ate,
        "relative_lift": relative_lift,
        "standard_error": se_ate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "z_statistic": z_statistic,
        "p_value": p_value,
    }