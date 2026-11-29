
import numpy as np
import pandas as pd
import joblib

from lightgbm import LGBMClassifier, LGBMRegressor


def create_outcome_model(params: dict) -> LGBMClassifier:
    """Create a LightGBM binary outcome model."""
    model_params = {
        **params,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
    }
    return LGBMClassifier(**model_params)


def fit_t_learner(
    X_train: pd.DataFrame,
    treatment_train: pd.Series,
    y_train: pd.Series,
    control_params: dict,
    treatment_params: dict,
) -> tuple[LGBMClassifier, LGBMClassifier]:
    """Fit separate outcome models for control and treatment groups."""

    control_mask = treatment_train == 0
    treatment_mask = treatment_train == 1

    control_model = create_outcome_model(control_params)
    treatment_model = create_outcome_model(treatment_params)

    control_model.fit(
        X_train.loc[control_mask],
        y_train.loc[control_mask],
    )

    treatment_model.fit(
        X_train.loc[treatment_mask],
        y_train.loc[treatment_mask],
    )

    return control_model, treatment_model


def predict_t_learner(
    control_model: LGBMClassifier,
    treatment_model: LGBMClassifier,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate potential outcomes and CATE using a T-Learner."""

    predicted_control = control_model.predict_proba(X)[:, 1]
    predicted_treatment = treatment_model.predict_proba(X)[:, 1]

    return pd.DataFrame(
        {
            "predicted_control": predicted_control,
            "predicted_treatment": predicted_treatment,
            "estimated_cate": predicted_treatment - predicted_control,
        },
        index=X.index,
    )


def create_tau_model(
    params: dict | None = None,
) -> LGBMRegressor:
    """Create a LightGBM regression model for imputed treatment effects."""

    default_params = {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": -1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
    }

    if params is not None:
        default_params.update(params)

    return LGBMRegressor(**default_params)


def fit_x_learner_second_stage(
    X_train: pd.DataFrame,
    treatment_train: pd.Series,
    y_train: pd.Series,
    predicted_control_train: np.ndarray,
    predicted_treatment_train: np.ndarray,
    params: dict | None = None,
) -> tuple[LGBMRegressor, LGBMRegressor]:
    """Fit second-stage X-Learner models to imputed treatment effects."""

    control_mask = treatment_train == 0
    treatment_mask = treatment_train == 1

    d_treatment = (
        y_train.loc[treatment_mask].to_numpy()
        - predicted_control_train[treatment_mask.to_numpy()]
    )

    d_control = (
        predicted_treatment_train[control_mask.to_numpy()]
        - y_train.loc[control_mask].to_numpy()
    )

    tau_treatment_model = create_tau_model(params)
    tau_control_model = create_tau_model(params)

    tau_treatment_model.fit(
        X_train.loc[treatment_mask],
        d_treatment,
    )

    tau_control_model.fit(
        X_train.loc[control_mask],
        d_control,
    )

    return tau_treatment_model, tau_control_model


def predict_x_learner(
    tau_treatment_model: LGBMRegressor,
    tau_control_model: LGBMRegressor,
    X: pd.DataFrame,
    propensity: float = 0.5,
) -> pd.DataFrame:
    """Estimate CATE using the X-Learner's second-stage models."""

    tau_treatment = tau_treatment_model.predict(X)
    tau_control = tau_control_model.predict(X)

    estimated_cate = (
        propensity * tau_control
        + (1 - propensity) * tau_treatment
    )

    return pd.DataFrame(
        {
            "tau_control_model": tau_control,
            "tau_treatment_model": tau_treatment,
            "estimated_cate": estimated_cate,
        },
        index=X.index,
    )


def save_model(model, path: str) -> None:
    """Save a fitted model."""
    joblib.dump(model, path)


def load_model(path: str):
    """Load a saved model."""
    return joblib.load(path)
