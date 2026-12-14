"""Write outputs/hourly_accept_share.csv (share of requests by hour of acceptance, per city)
from outputs/pickup_clean.parquet (Notebook 01). Run from the repository root."""
import pandas as pd

pc = pd.read_parquet("outputs/pickup_clean.parquet", columns=["city", "accept_time"])
pc["hour"] = pc.accept_time.dt.hour
h = pc.groupby([pc.city.astype(str), "hour"]).size().rename("n").reset_index()
h["share"] = h.n / h.groupby("city").n.transform("sum")
h.to_csv("outputs/hourly_accept_share.csv", index=False)
print(h[h.hour.between(7, 8)].groupby("city").share.sum().round(3))
