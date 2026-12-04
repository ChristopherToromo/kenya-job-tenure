"""Report figures. Categorical slots: blue, orange, aqua, yellow; grey = reference."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src import config

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def tenure_histogram(df, fname="01_years_with_employer.png"):
    t = np.floor(df["tenure_years"].clip(upper=30))
    h = pd.Series(df[config.WEIGHT].values, index=t).groupby(level=0).sum()
    h = h / h.sum() * 100
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(h.index, h.values, width=0.8, color=[SERIES[1] if i == 0 else SERIES[0] for i in h.index])
    ax.text(1.0, h.iloc[0] * 0.95, f"{h.iloc[0]:.0f}% joined their employer\nless than a year ago", fontsize=9, color=INK)
    ax.set_xlabel("Full years with current employer (30+ grouped at 30)")
    ax.set_ylabel("Share of paid employees (%)")
    ax.set_title("How long Kenyan employees have been with their employer")
    ax.grid(axis="x", visible=False)
    _save(fig, fname)


def hire_survival(curves: dict, title: str, fname: str):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, (name, s) in enumerate(curves.items()):
        ax.plot(s.index, s.values * 100, color=SERIES[i % len(SERIES)], marker="o", markersize=3,
                label=f"{name}: median {s.attrs['median']:.1f} yrs" if np.isfinite(s.attrs["median"]) else f"{name}: median 30+ yrs")
    ax.axhline(50, color=GREY, linestyle="--", linewidth=1)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 102)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("Years since hire")
    ax.set_ylabel("Estimated share still with the employer (%)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, fname)


def group_dots(tables: dict, fname: str, title: str):
    rows = [(f"{g}: {k}", r) for g, t in tables.items() for k, r in t.iterrows()]
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * len(rows) + 1.3))
    for i, (label, r) in enumerate(rows[::-1]):
        ax.hlines(i, r["lo"] * 100, r["hi"] * 100, color=SERIES[0], linewidth=2, alpha=0.5)
        ax.scatter(r["short_share"] * 100, i, color=SERIES[0], s=32, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(61, i, f"{r['short_share']:.0%}   median {r['median_years']:.1f} yrs   (n={int(r['n'])})",
                va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_xlabel("With employer less than 12 months (%, survey-weighted, 95% CI)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def odds_ratios(t: pd.DataFrame, fname="05_odds_ratios_short_tenure.png"):
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 0.34 * len(t) + 1.3))
    y = np.arange(len(t))
    colors = [SERIES[1] if (p < 0.05 and o > 1) else SERIES[0] if p < 0.05 else GREY
              for p, o in zip(t["p"], t["odds_ratio"])]
    ax.hlines(y, t["lower_95"], t["upper_95"], color=colors, linewidth=2)
    ax.scatter(t["odds_ratio"], y, color=colors, s=32, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(1, color=GREY, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ticks = [0.1, 0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:g}x" for x in ticks])
    ax.set_yticks(y)
    ax.set_yticklabels(t.index, fontsize=8)
    ax.set_xlabel("Odds of being under 12 months with the employer (95% CI)\nblue = more stable, orange = less stable, grey = not significant")
    ax.set_title("What predicts short job tenure, all else equal")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)
