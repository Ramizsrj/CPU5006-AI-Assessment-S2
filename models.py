"""Step 2: the two machine learning models, each with its own preparation."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
import numpy as np

SEED = 2027


def one_hot():
    # Categories seen fewer than 50 times in training share one "rare" column.
    # A category never seen in training is also treated as rare.
    return OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist",
                         sparse_output=False, dtype=np.float32)


def logistic_regression(numeric, categorical, C=1.0):
    # log(1+x) tames long tails (lead time, price); scaling puts all numbers
    # on one footing so the L2 penalty treats them alike.
    scale = Pipeline([("log", FunctionTransformer(np.log1p)),
                      ("scale", StandardScaler())])
    prep = ColumnTransformer([("num", scale, numeric),
                              ("cat", one_hot(), categorical)])
    return Pipeline([("prep", prep),
                     ("model", LogisticRegression(C=C, max_iter=2000))])


def random_forest(numeric, categorical, min_samples_leaf=5, max_features="sqrt",
                  n_estimators=200):
    # Trees split on order only, so numbers need no scaling.
    prep = ColumnTransformer([("num", "passthrough", numeric),
                              ("cat", one_hot(), categorical)])
    return Pipeline([("prep", prep),
                     ("model", RandomForestClassifier(
                         n_estimators=n_estimators, max_features=max_features,
                         min_samples_leaf=min_samples_leaf, n_jobs=-1,
                         random_state=SEED))])
