"""Extra checks: who gains from copies, and what do the errors mean for a hotel?"""
import pandas as pd
from analyse import auc
from prepare import load, twin_id, NUMERIC, CATEGORICAL

df = load(); t = pd.Series(twin_id(df, NUMERIC + CATEGORICAL)); has = (t.map(t.value_counts()) > 1).to_numpy()
d = pd.read_pickle("results/scores_main.pkl"); d["copy"] = has[d.row]
rows = []
for (c, w, mod, k, r), g in d.groupby(["copy", "window", "model", "method", "repeat"]):
    rows.append([c, mod, k, auc(g.y.to_numpy(), g.score.to_numpy())])
r = pd.DataFrame(rows, columns=["has_copy", "model", "method", "auc"])
r = r.groupby(["has_copy", "model", "method"]).auc.mean().unstack()[["random", "twin", "date", "forward"]]
print("AUC within bookings that have a copy, and those that do not\n", r.round(3)); r.to_csv("results/copies_vs_singles.csv")
f = d[(d.repeat == 0) & d.method.isin(["random", "forward"])]
q = f.groupby(["window", "model", "method"], sort=False).agg(n=("y", "size"), actual=("y", "sum"), expected=("score", "sum")).reset_index()
q["error_pct"] = 100 * (q.expected / q.actual - 1)
print("Expected against actual cancellations\n", q.round(1).to_string()); q.to_csv("results/expected_cancellations.csv", index=False)
print(q.groupby(["model","method"])[["actual","expected"]].sum())
