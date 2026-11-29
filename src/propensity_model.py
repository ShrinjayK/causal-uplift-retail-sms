import joblib
import optuna
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


def prepare_model_features(
    data: pd.DataFrame,
    target_column: str = "target",
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare customer features and target for outcome modeling."""

    excluded_columns = [
        "client_id",
        "treatment_flg",
        target_column,
        "first_purchase_date",
        "last_purchase_date",
        "first_issue_date",
        "first_redeem_date",
    ]

    X = data.drop(
        columns=excluded_columns,
        errors="ignore",
    ).copy()

    if "gender" in X.columns:
        X = pd.get_dummies(
            X,
            columns=["gender"],
            dtype=int,
        )

    X = X.astype("float32")
    y = data[target_column].astype(int)

    return X, y


def create_propensity_baseline_model(
    random_state: int = 42,
) -> LGBMClassifier:
    """Create the untuned control-arm conversion model."""

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        random_state=random_state,
        n_jobs=2,
        verbosity=-1,
    )


def tune_propensity_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 30,
    random_state: int = 42,
) -> tuple[dict, optuna.Study]:
    """Tune a LightGBM control-arm outcome model using ROC-AUC."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.1, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 20, 100
            ),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 10.0, log=True
            ),
            "random_state": random_state,
            "n_jobs": 2,
            "verbosity": -1,
        }

        model = LGBMClassifier(**params)

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=random_state,
        )

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )

        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params, study


def evaluate_binary_classifier(
    model: LGBMClassifier,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Evaluate binary conversion predictions."""

    probabilities = model.predict_proba(X)[:, 1]

    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "log_loss": log_loss(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
    }


def save_model(model, path: str) -> None:
    """Save a fitted model."""

    joblib.dump(model, path)


def load_model(path: str):
    """Load a saved model."""

    return joblib.load(path)
