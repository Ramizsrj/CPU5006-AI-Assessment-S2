"""Step 3: score the SAME future bookings under four testing methods.

For each quarter ("window") every booking arriving in it is scored once by:
  random   ordinary 5-fold test: training rows are a random mix of past and
           same-quarter bookings (what most studies do)
  twin     as random, but no training row may be an exact copy of a test row
  date     as twin, but no training row may arrive on a test arrival date
  forward  training rows are past arrivals only (what a hotel would really have)
Training size is the same in all four, so only the TYPE of training row changes.

Usage: python experiment.py            (about an hour on two cores)
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prepare import (load, twin_id, NUMERIC, CATEGORICAL,
                     SUSPECT_NUMERIC, SUSPECT_CATEGORICAL)
from models import logistic_regression, random_forest, SEED

WINDOWS = {"2016 Q3": ("2016-07-01", "2016-10-01"),
           "2016 Q4": ("2016-10-01", "2017-01-01"),
           "2017 Q1": ("2017-01-01", "2017-04-01"),
           "2017 Q2": ("2017-04-01", "2017-07-01"),
           "2017 Jul-Aug": ("2017-07-01", "2017-09-01")}
METHODS = ["random", "twin", "date", "forward"]
FOLDS = 5
REPEATS = 2


def fit_score(model, df, y, columns, train, test):
    model.fit(df.loc[train, columns], y[train])
    return model.predict_proba(df.loc[test, columns])[:, 1]


def folds_for(method, window, twins, dates, rng):
    """Give each booking in the window a fold number from 0 to 4."""
    if method == "random":
        units = np.arange(len(window))              # every row on its own
    elif method == "twin":
        units = pd.factorize(twins[window])[0]      # copies stay together
    else:
        units = pd.factorize(dates[window])[0]      # whole days stay together
    fold_of_unit = rng.permutation(units.max() + 1) % FOLDS
    return fold_of_unit[units]


def run_window(df, y, twins, columns, make_model, start, end, method, rng):
    dates = df.arrival.to_numpy()
    past = np.flatnonzero(dates < np.datetime64(start))
    window = np.flatnonzero((dates >= np.datetime64(start))
                            & (dates < np.datetime64(end)))
    if method == "forward":
        return window, fit_score(make_model(), df, y, columns, past, window)
    fold = folds_for(method, window, twins, dates, rng)
    scores = np.empty(len(window))
    for k in range(FOLDS):
        test = window[fold == k]
        pool = np.concatenate([past, window[fold != k]])
        if method in ("twin", "date"):
            pool = pool[~np.isin(twins[pool], twins[test])]
        train = rng.choice(pool, size=min(len(past), len(pool)), replace=False)
        scores[fold == k] = fit_score(make_model(), df, y, columns, train, test)
    return window, scores


def tune(df, y):
    """Choose settings on the first year only, by forward validation.
    The choice random validation would have made is recorded for comparison."""
    columns = NUMERIC + CATEGORICAL
    year1 = np.flatnonzero(df.arrival < "2016-07-01")
    late = (df.arrival.iloc[year1] >= "2016-04-01").to_numpy()
    shuffled = np.random.default_rng(SEED).permutation(late)
    rows = []
    for how, held in [("forward", late), ("random", shuffled)]:
        tr, va = year1[~held], year1[held]
        for C in [0.01, 0.1, 1, 10]:
            s = fit_score(logistic_regression(NUMERIC, CATEGORICAL, C), df, y, columns, tr, va)
            rows.append([how, "LR", f"C={C}", roc_auc_score(y[va], s)])
        for leaf in [1, 5, 20, 50]:
            for mf in ["sqrt", 0.3]:
                s = fit_score(random_forest(NUMERIC, CATEGORICAL, leaf, mf), df, y, columns, tr, va)
                rows.append([how, "RF", f"leaf={leaf}, features={mf}", roc_auc_score(y[va], s)])
    out = pd.DataFrame(rows, columns=["validation", "model", "setting", "auc"])
    out.to_csv("results/tuning.csv", index=False)
    best = out.loc[out.groupby(["validation", "model"]).auc.idxmax()]
    print(best.to_string(index=False), flush=True)
    return best


def run(name, df, models, methods, repeats, num, cat):
    """Run one full experiment and save every individual score."""
    y = df.is_canceled.to_numpy()
    columns = num + cat
    twins = twin_id(df, columns)
    parts = []
    for w, (start, end) in WINDOWS.items():
        for model_name, make in models.items():
            for method in methods:
                for r in range(1 if method == "forward" else repeats):
                    # Same seed for both models, so they see identical splits.
                    rng = np.random.default_rng([SEED, r, METHODS.index(method)])
                    idx, s = run_window(df, y, twins, columns, make, start, end, method, rng)
                    parts.append(pd.DataFrame({
                        "window": w, "model": model_name, "method": method, "repeat": r,
                        "row": idx, "date": df.arrival.to_numpy()[idx],
                        "advance": (df.booked.to_numpy()[idx] >= np.datetime64(start)),
                        "y": y[idx], "score": s.astype(np.float32)}))
                    print(name, w, model_name, method, r, round(roc_auc_score(y[idx], s), 4), flush=True)
    pd.concat(parts).to_pickle(f"results/scores_{name}.pkl")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    df = load()
    best = tune(df, df.is_canceled.to_numpy())
    pick = best[best.validation == "forward"].set_index("model").setting
    C = float(pick["LR"].split("=")[1])
    leaf, mf = [p.split("=")[1] for p in pick["RF"].split(", ")]
    leaf, mf = int(leaf), (mf if mf == "sqrt" else float(mf))
    json.dump({"C": C, "leaf": leaf, "max_features": mf}, open("results/settings.json", "w"))

    def models(num, cat, rf_leaf=leaf):
        return {"LR": lambda: logistic_regression(num, cat, C),
                "RF": lambda: random_forest(num, cat, rf_leaf, mf)}

    run("main", df, models(NUMERIC, CATEGORICAL), METHODS, REPEATS, NUMERIC, CATEGORICAL)
    # Sensitivity tests (one repeat, without the date step, to save time)
    short = ["random", "twin", "forward"]
    num, cat = NUMERIC + SUSPECT_NUMERIC, CATEGORICAL + SUSPECT_CATEGORICAL
    run("suspect_fields", df, models(num, cat), short, 1, num, cat)
    raw = [c for c in df.columns if c not in ("arrival", "booked", "arrival_weekday")]
    once = df.drop_duplicates(raw).reset_index(drop=True)
    print("rows after removing copies", len(once))
    run("copies_removed", once, models(NUMERIC, CATEGORICAL), short, 1, NUMERIC, CATEGORICAL)
    deep = {"RF": lambda: random_forest(NUMERIC, CATEGORICAL, 1, mf)}
    run("full_depth_forest", df, deep, short, 1, NUMERIC, CATEGORICAL)
