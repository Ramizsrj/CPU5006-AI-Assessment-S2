"""Are summed probabilities right for bookings that are still open when the window begins?"""
import numpy as np
import pandas as pd
from experiment import WINDOWS
from prepare import load
df = load(); st = pd.to_datetime(df.reservation_status_date)
d = pd.read_pickle("results/scores_main.pkl"); d = d[(d.repeat == 0) & d.method.isin(["random", "forward"])]
start = pd.to_datetime(d.window.map({k: v[0] for k, v in WINDOWS.items()})).to_numpy()
new = df.booked.to_numpy()[d.row] >= start
closed = ~new & (d.y == 1).to_numpy() & (st.to_numpy()[d.row] < start)
d["state"] = np.where(new, "booked after start", np.where(closed, "cancelled before start", "open at start"))
q = d.groupby(["method", "model", "state"]).agg(n=("y", "size"), actual=("y", "sum"), expected=("score", "sum"))
q["error_pct"] = 100 * (q.expected / q.actual - 1); print(q.round(1).to_string()); q.to_csv("results/open_bookings.csv")
from analyse import auc
r = d[(d.state == "open at start") & (d.method == "forward")]
a = pd.Series({k: auc(g.y.to_numpy(), g.score.to_numpy()) for k, g in r.groupby(["model", "window"])}).groupby(level=0).mean()
print("Forward AUC for bookings open at the start (mean of windows)\n", a.round(4)); a.to_csv("results/open_bookings_auc.csv")
