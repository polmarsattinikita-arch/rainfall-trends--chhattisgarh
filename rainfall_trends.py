"""Rainfall trends at two IMD 0.25-degree grid points, 1901-2000.
Usage: python rainfall_trends.py point1.csv point2.csv
Needs: pandas, scipy, matplotlib
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HEAVY = 64.5  # mm per day


def load(path):
    d = pd.read_csv(path)
    iso = str(d.time.iloc[0])[4] == "-"
    d["time"] = pd.to_datetime(d.time, format="%Y-%m-%d" if iso else "%d-%m-%Y")
    return d.set_index("time").rain


def yearly(rain):
    g = rain.groupby(rain.index.year)
    return pd.DataFrame({
        "total_mm": g.sum(),
        "heavy_days": g.apply(lambda x: (x >= HEAVY).sum()),
        "intensity_mm": g.apply(lambda x: x[x >= HEAVY].mean()),
    })


fig, ax = plt.subplots(figsize=(12, 5))
for i, path in enumerate(sys.argv[1:], 1):
    y = yearly(load(path))
    y.to_csv(f"point{i}_yearly.csv", index_label="year")
    print(f"Point {i}: mean annual rainfall {y.total_mm.mean():.0f} mm")
    for name, s in y.items():
        s = s.dropna()
        slope = stats.linregress(s.index, s).slope * 100
        p = stats.kendalltau(s.index, s).pvalue  # Mann-Kendall-type test
        print(f"  {name}: {slope:+.2f} per 100 years (p = {p:.3g})")
    ax.plot(y.index, y.total_mm, label=f"Point {i}")
ax.set_xlabel("Year")
ax.set_ylabel("Annual rainfall (mm)")
ax.legend()
fig.savefig("annual_rainfall.png", dpi=150)
