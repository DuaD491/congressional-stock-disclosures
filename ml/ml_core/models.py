"""Model zoo and scoring helpers shared by all experiments."""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


def logistic_l2_model(*, c: float = 1.0) -> LogisticRegression:
    """Fresh balanced Logistic L2 model with explicit regularization."""
    if c <= 0:
        raise ValueError("Logistic L2 C must be positive")
    return LogisticRegression(
        C=float(c),
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
        solver="lbfgs",
    )


def model_specs() -> list[tuple[str, object]]:
    """All evaluated model families with their fixed hyperparameters."""
    specs = [
        (
            "logistic_l2",
            logistic_l2_model(c=1.0),
        ),
        (
            "logistic_l1",
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                l1_ratio=1.0,
                max_iter=3000,
                random_state=42,
                solver="liblinear",
            ),
        ),
        (
            "ridge_classifier",
            RidgeClassifier(class_weight="balanced", random_state=42),
        ),
        (
            "gaussian_nb",
            GaussianNB(),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                class_weight="balanced_subsample",
                max_depth=8,
                min_samples_leaf=20,
                n_estimators=300,
                n_jobs=-1,
                random_state=42,
            ),
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                class_weight="balanced",
                max_depth=8,
                min_samples_leaf=20,
                n_estimators=300,
                n_jobs=-1,
                random_state=42,
            ),
        ),
        (
            "gradient_boosting",
            GradientBoostingClassifier(
                learning_rate=0.03,
                max_depth=2,
                n_estimators=250,
                random_state=42,
                subsample=0.8,
            ),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                l2_regularization=0.1,
                learning_rate=0.03,
                max_iter=250,
                max_leaf_nodes=15,
                random_state=42,
            ),
        ),
        (
            "shallow_mlp",
            MLPClassifier(
                alpha=0.01,
                early_stopping=True,
                hidden_layer_sizes=(16,),
                learning_rate_init=0.001,
                max_iter=500,
                n_iter_no_change=20,
                random_state=42,
                validation_fraction=0.15,
            ),
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            (
                "xgboost",
                XGBClassifier(
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    learning_rate=0.03,
                    max_depth=2,
                    n_estimators=250,
                    n_jobs=-1,
                    objective="binary:logistic",
                    random_state=42,
                    reg_lambda=2.0,
                    subsample=0.8,
                    tree_method="hist",
                ),
            )
        )
    return specs


def shallow_mlp_model() -> object:
    """Fresh clone of the shallow MLP spec (the focused-MLP base model)."""
    for name, model in model_specs():
        if name == "shallow_mlp":
            return clone(model)
    raise SystemExit("shallow_mlp model spec not found")


def score_model(model: object, x: np.ndarray) -> np.ndarray:
    """Positive-class probability, decision function, or raw prediction."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        return np.asarray(proba[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float)
    return np.asarray(model.predict(x), dtype=float)
