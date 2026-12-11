"""Reference times (P05 per sector x runway) and additional ASMA time from data/derived/arrivals_dxb.parquet.
Aggregates only. NOTE: references here use all data (descriptive); the ML pipeline must use train-only references."""

import pandas as pd

from airspace.labels import sector_of

a = pd.read_parquet("data/derived/arrivals_dxb.parquet")
v = a[a.valid].copy()
v["combo"] = [f"{sector_of('DXB', b)}-{r}" for b, r in zip(v.entry_bearing, v.runway)]
g = v.groupby("combo").transit_s
ref = g.quantile(0.05)
nle = v.assign(r=v.combo.map(ref)).query("transit_s <= r").groupby("combo").size()
t = pd.DataFrame({"n": g.size(), "p05_min": (ref / 60).round(1), "n_le_p05": nle,
                  "median_min": (g.median() / 60).round(1)}).sort_values("n", ascending=False)
print(t.head(8).to_string())
ok = v[v.combo.map(nle).fillna(0) >= 20].copy()
ok["add"] = (ok.transit_s - ok.combo.map(ref)) / 60
print(f"flights with a valid reference: {len(ok)} of {len(v)} valid ({len(ok) / len(v):.0%})")
print(f"additional ASMA min: mean {ok['add'].mean():.1f}, median {ok['add'].median():.1f}, p90 {ok['add'].quantile(.9):.1f}")
h = pd.to_datetime(ok.landing_t, unit="s", utc=True).dt.tz_convert("Asia/Dubai").dt.hour
print("mean by Dubai hour:", " ".join(f"{k:02d}:{x:.1f}" for k, x in ok.groupby(h)["add"].mean().items()))
