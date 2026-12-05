"""Model definitions: a geometry-only baseline, a full logistic regression and gradient boosting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import N_SPLITS, RANDOM_STATE
from .features import BASELINE_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_baseline() -> Pipeline:
    """Logistic regression on distance and angle only."""
    return Pipeline([
        ("scale", ColumnTransformer([("num", StandardScaler(), BASELINE_FEATURES)])),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def make_logreg() -> Pipeline:
    """Logistic regression on all features (median-imputed, scaled, one-hot encoded)."""
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])


def make_gbm() -> Pipeline:
    """Histogram gradient boosting; handles missing values and non-linearities natively."""
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL_FEATURES),
    ])
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=250, max_depth=3, min_samples_leaf=40,
        l2_regularization=1.0, random_state=RANDOM_STATE,
        categorical_features=[len(NUMERIC_FEATURES) + i for i in range(len(CATEGORICAL_FEATURES))],
    )
    return Pipeline([("pre", pre), ("clf", gbm)])


MODELS = {
    "Baseline (distance + angle)": make_baseline,
    "Logistic regression (all features)": make_logreg,
    "Gradient boosting": make_gbm,
}


def out_of_fold_predictions(make_model, X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> np.ndarray:
    """Predict every shot with a model that never saw its match (grouped K-fold).

    Splitting by match prevents leakage: shots from one match share context.
    """
    preds = np.zeros(len(X))
    for train_idx, test_idx in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return preds
