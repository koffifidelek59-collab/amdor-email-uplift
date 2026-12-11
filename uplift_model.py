"""Two-model (T-learner) uplift model of the AMDOR e-mail targeting project.

uplift(x) = P(visit | e-mail, x) - P(visit | no e-mail, x), each probability from its own
scikit-learn pipeline (one-hot encoding + scaling + logistic regression), random_state = 42.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Same label fix as in the notebook: 'Surburban' is spelt 'Suburban'."""
    d = raw.copy()
    d["zip_code"] = d["zip_code"].replace({"Surburban": "Suburban"})
    return d


def make_pipeline(C_reg: float = 1.0) -> Pipeline:
    """The Module 6 pipeline: one-hot encoding + scaling + logistic regression."""
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL)])
    return Pipeline([("prep", pre), ("clf", LogisticRegression(C=C_reg, max_iter=2000, random_state=SEED))])


class TwoModelUplift:
    """One visit model for e-mailed customers, one for control customers; uplift = the gap."""

    def __init__(self, C_reg: float = 1.0):
        self.m1, self.m0 = make_pipeline(C_reg), make_pipeline(C_reg)

    def fit(self, d: pd.DataFrame) -> "TwoModelUplift":
        t = d["treatment"] == 1
        self.m1.fit(d.loc[t, FEATURES], d.loc[t, "visit"])
        self.m0.fit(d.loc[~t, FEATURES], d.loc[~t, "visit"])
        return self

    def predict_parts(self, d: pd.DataFrame):
        return self.m1.predict_proba(d[FEATURES])[:, 1], self.m0.predict_proba(d[FEATURES])[:, 1]

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        p1, p0 = self.predict_parts(d)
        return p1 - p0
