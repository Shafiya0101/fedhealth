"""Dataset loading and preprocessing.

Provides a synthetic heart-disease generator that matches the standard
UCI/Kaggle schema, plus a loader for a real ``heart.csv`` if you have one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Standard UCI/Kaggle heart-disease feature schema.
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "thalach", "exang", "oldpeak",
]
TARGET = "target"


def make_heart(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic heart-disease dataset matching the UCI schema.

    The target is produced from a latent clinical-risk logistic model, so the
    features carry genuine (noisy) predictive signal rather than being random.
    """
    rng = np.random.default_rng(seed)

    age = rng.normal(54, 9, n).clip(29, 77)
    sex = rng.integers(0, 2, n)                  # 1 = male
    cp = rng.integers(0, 4, n)                    # chest-pain type (0-3)
    trestbps = rng.normal(132, 17, n).clip(94, 200)   # resting blood pressure
    chol = rng.normal(246, 52, n).clip(126, 564)      # serum cholesterol
    fbs = (rng.random(n) < 0.15).astype(int)          # fasting blood sugar > 120
    thalach = rng.normal(150, 23, n).clip(71, 202)    # max heart rate
    exang = rng.integers(0, 2, n)                     # exercise-induced angina
    oldpeak = rng.gamma(1.5, 0.7, n).clip(0, 6.2)     # ST depression

    z = (
        0.04 * (age - 54) + 0.5 * sex + 0.4 * cp
        + 0.02 * (trestbps - 132) + 0.004 * (chol - 246)
        + 0.3 * fbs - 0.03 * (thalach - 150)
        + 0.8 * exang + 0.6 * oldpeak - 1.2
    )
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)

    df = pd.DataFrame(
        np.column_stack([age, sex, cp, trestbps, chol, fbs, thalach, exang, oldpeak]),
        columns=FEATURES,
    )
    df[TARGET] = y
    return df


def load_heart(csv_path: str | None = None, n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Load the heart-disease dataset.

    If ``csv_path`` is given, read it (expects the standard columns plus a
    ``target`` column). Otherwise return a reproducible synthetic dataset.
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        return df[FEATURES + [TARGET]].copy()
    return make_heart(n=n, seed=seed)


@dataclass
class HeartSplits:
    """Container for standardized train/test arrays and the fitted scaler."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def prepare_splits(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> HeartSplits:
    """Split into train/test and standardize features using train statistics."""
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy(dtype=np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    scaler = StandardScaler().fit(X_tr)
    return HeartSplits(
        X_train=scaler.transform(X_tr).astype(np.float32),
        X_test=scaler.transform(X_te).astype(np.float32),
        y_train=y_tr,
        y_test=y_te,
        scaler=scaler,
    )
