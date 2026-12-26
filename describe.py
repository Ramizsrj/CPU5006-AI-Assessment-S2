"""Facts about the data that the paper quotes."""
import numpy as np
import pandas as pd
from prepare import load, twin_id, NUMERIC, CATEGORICAL
from experiment import WINDOWS

df = load()
X = NUMERIC + CATEGORICAL
raw = [c for c in df.columns if c not in ("arrival", "booked", "arrival_weekday")]
print("rows", len(df), "cancelled", round(df.is_canceled.mean(), 4))
print("rows identical to an earlier row on all columns", df.duplicated(raw).sum())
t = pd.Series(twin_id(df, X)); size = t.map(t.value_counts())
print("rows with a predictor twin", (size > 1).mean().round(4),
      "cancelled: twins", df.is_canceled[size > 1].mean().round(3), "singles", df.is_canceled[size == 1].mean().round(3))
g = df.is_canceled.groupby(t).agg(["size", "sum"]); g = g[g["size"] > 1]
pairs = (g["size"] * (g["size"] - 1) / 2).sum()
same = (g["sum"] * (g["sum"] - 1) / 2 + (g["size"] - g["sum"]) * (g["size"] - g["sum"] - 1) / 2).sum()
print("pairs of twins with the same outcome (row weighted)",
      round(sum(((g["sum"] * (g["sum"] - 1) + (g["size"] - g["sum"]) * (g["size"] - g["sum"] - 1)) / (g["size"] - 1))) / g["size"].sum(), 3))
print("group sizes: median", g["size"].median(), "max", g["size"].max())
rows = []
for w, (a, b) in WINDOWS.items():
    past = df.arrival < a; win = (df.arrival >= a) & (df.arrival < b)
    ag = set(df.agent[past])
    rows.append([w, past.sum(), win.sum(), df.is_canceled[past].mean(), df.is_canceled[win].mean(),
                 (size[win] > 1).mean(), t[win].isin(set(t[past])).mean(), (~df.agent[win].isin(ag)).mean(),
                 (df.booked[win] >= a).mean(), df.lead_time[past].median(), df.lead_time[win].median(),
                 (df.market_segment[past] == "Online TA").mean(), (df.market_segment[win] == "Online TA").mean(),
                 (df.market_segment[win] == "Groups").mean(), df.arrival[win].nunique()])
r = pd.DataFrame(rows, columns=["window", "past", "n", "rate_past", "rate", "twin_share", "twin_in_past", "new_agent",
     "booked_after_start", "lead_past", "lead", "online_past", "online", "groups", "days"])
print(r.round(3).to_string()); r.to_csv("results/windows.csv", index=False)
print("pooled test bookings", r.n.sum())
print("share of copied bookings in groups of five or more", round((size[size > 1] >= 5).mean(), 3))
