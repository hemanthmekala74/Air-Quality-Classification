"""Shared helpers: data loading, preprocessing, model zoo, evaluation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "updated_pollution_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

TARGET = "Air Quality"
CLASS_ORDER = ["Good", "Moderate", "Poor", "Hazardous"]  # ordinal: best -> worst
FEATURES = [
    "Temperature",
    "Humidity",
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "Proximity_to_Industrial_Areas",
    "Population_Density",
]
RANDOM_STATE = 42


def load_data(path=DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Copy 'updated_pollution_dataset.csv' into the 'data' folder."
        )
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = RANDOM_STATE):
    """Stratified train/test split. Target is encoded as 0..3 following CLASS_ORDER."""
    X = df[FEATURES]
    y = df[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def get_models(seed: int = RANDOM_STATE) -> dict:
    """Model zoo. Scaling is inside the pipeline so there is no train/test leakage."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7))]
        ),
        "Decision Tree": Pipeline(
            [
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=8, class_weight="balanced", random_state=seed
                    ),
                )
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                )
            ]
        ),
        "Gradient Boosting": Pipeline(
            [("clf", GradientBoostingClassifier(random_state=seed))]
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    """Return accuracy, F1 scores, per-class report and confusion matrix."""
    pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
        "report": classification_report(
            y_test,
            pred,
            labels=list(range(len(CLASS_ORDER))),
            target_names=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test, pred, labels=list(range(len(CLASS_ORDER)))
        ).tolist(),
    }


def feature_importance(model, X_test=None, y_test=None) -> pd.Series:
    """Native importances for tree models, |coef| for linear, permutation otherwise."""
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imp = np.abs(clf.coef_).mean(axis=0)
    else:
        from sklearn.inspection import permutation_importance

        imp = permutation_importance(
            model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1
        ).importances_mean
    return pd.Series(imp, index=FEATURES).sort_values(ascending=False)
