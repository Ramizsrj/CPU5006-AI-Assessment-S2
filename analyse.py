"""Step 4: turn the saved scores into the tables and figures in the paper."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             matthews_corrcoef, f1_score, accuracy_score)
from prepare import load, twin_id, NUMERIC, CATEGORICAL

METHODS = ["random", "twin", "date", "forward"]
LABEL = {"random": "Random", "twin": "Copies blocked", "date": "Days blocked", "forward": "Forward"}
COLOUR = {"LR": "#2a78d6", "RF": "#c2571a"}
NAME = {"LR": "Logistic regression", "RF": "Random forest"}
BOOT = 1000


def auc(y, s, w=None):
    """ROC-AUC; w = how many times each booking was drawn in the bootstrap."""
    if w is None:
        r = rankdata(s); p = y.sum(); n = len(y) - p
        return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)
    # s must be pre-sorted; group equal scores so ties count one half
    y_s, g = s
    pos = np.bincount(g, w * y_s); neg = np.bincount(g, w * (1 - y_s))
    below = np.cumsum(neg) - neg
    return (pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum())


def metrics(name):
    d = pd.read_pickle(f"results/scores_{name}.pkl")
    out = []
    for key, g in d.groupby(["window", "model", "method", "repeat"], sort=False):
        y, s = g.y.to_numpy(), g.score.to_numpy()
        lab = s >= 0.5
        a = g.advance.to_numpy()
        out.append([*key, len(g), y.mean(), auc(y, s), average_precision_score(y, s),
                    brier_score_loss(y, s), accuracy_score(y, lab), f1_score(y, lab),
                    matthews_corrcoef(y, lab), s.mean(), auc(y[a], s[a]), a.mean()])
    m = pd.DataFrame(out, columns=["window", "model", "method", "repeat", "n", "rate", "auc", "pr_auc",
                                   "brier", "accuracy", "f1", "mcc", "mean_score", "auc_new_bookings", "share_new"])
    m = m.groupby(["window", "model", "method"], sort=False).mean().drop(columns="repeat").reset_index()
    m.to_csv(f"results/metrics_{name}.csv", index=False)
    return d, m


def bootstrap(d, methods):
    """Redraw whole arrival dates, so bookings for one day stay together."""
    rng = np.random.default_rng(7)
    draws = {}
    for w, dw in d.groupby("window", sort=False):
        base = dw[(dw.model == dw.model.iloc[0]) & (dw.method == "forward")].sort_values("row")
        day, days = pd.factorize(base.date)
        W = np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[day]
                      for _ in range(BOOT)]).astype(float)
        for (m, k, r), g in dw.groupby(["model", "method", "repeat"], sort=False):
            g = g.sort_values("row"); s = g.score.to_numpy(); o = np.argsort(s, kind="stable")
            grp = np.unique(s[o], return_inverse=True)[1]; y = g.y.to_numpy()[o].astype(float)
            draws.setdefault((m, k), {}).setdefault(w, []).append(
                [auc(None, (y, grp), W[b][o]) for b in range(BOOT)])
    # average repeats, then the five windows equally
    return {mk: np.mean([np.mean(v, axis=0) for v in ws.values()], axis=0) for mk, ws in draws.items()}


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5]); return f"[{lo:.3f}, {hi:.3f}]"


def ladder(name, methods):
    d, m = metrics(name)
    b = bootstrap(d, methods)
    mean = m.groupby(["model", "method"]).auc.mean()
    rows = []
    steps = [(methods[0], methods[-1])] + list(zip(methods[:-1], methods[1:]))
    for mod in m.model.unique():
        for k in methods:
            rows.append([mod, "level", k, mean[mod, k], ci(b[mod, k])])
        for a, c in steps:
            rows.append([mod, "drop", f"{a}->{c}", mean[mod, a] - mean[mod, c], ci(b[mod, a] - b[mod, c])])
    if m.model.nunique() == 2:
        for k in methods:
            rows.append(["RF-LR", "gap", k, mean["RF", k] - mean["LR", k], ci(b["RF", k] - b["LR", k])])
        for a, c in steps:
            x = (b["RF", a] - b["RF", c]) - (b["LR", a] - b["LR", c])
            v = (mean["RF", a] - mean["RF", c]) - (mean["LR", a] - mean["LR", c])
            rows.append(["RF-LR", "extra drop", f"{a}->{c}", v, ci(x)])
    t = pd.DataFrame(rows, columns=["model", "kind", "what", "value", "ci95"])
    t.to_csv(f"results/ladder_{name}.csv", index=False)
    print("\n==", name, "\n", t.round(4).to_string(index=False))
    print(m.groupby(["model", "method"], sort=False)[["auc", "pr_auc", "brier", "accuracy", "f1", "mcc", "mean_score", "rate", "auc_new_bookings", "share_new"]].mean().round(3).to_string())
    return d, m, t


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["main", "suspect_fields", "copies_removed", "full_depth_forest"]
    for n in names:
        meth = METHODS if n == "main" else ["random", "twin", "forward"]
        d, m, t = ladder(n, meth)
        if n == "main":
            rate = m[m.method == "forward"].groupby("window").rate.first()
            print("Brier score of a constant forecast at each window's own rate:",
                  round((rate * (1 - rate)).mean(), 3))
            print(m.pivot_table(index=["window", "n", "rate"], columns=["model", "method"], values="auc", sort=False).round(3).to_string())
