"""Step 2 - Features.

Turns each clean day into a set of yes/no "items" (TT03 discretization with
domain cut-offs, TT11 transactions). The headache is the item H.
Cut-offs were fixed from common sense / health guidelines, before looking at
which days had headaches.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# name: (description for the report, function day-frame -> boolean Series)
SAME_DAY = {
    "high_stress":    ("stress $\\geq$ 4 (of 5)",            lambda d: d.stress >= 4),
    "short_sleep":    ("slept $<$ 6.5 h last night",         lambda d: d.sleep_h < 6.5),
    "poor_sleep":     ("sleep quality $\\leq$ 5 (of 10)",    lambda d: d.sleep_quality <= 5),
    "caffeine_2plus": ("$\\geq$ 2 cups of caffeine",         lambda d: d.caffeine >= 2),
    "low_water":      ("$\\leq$ 2 glasses of water",         lambda d: d.water <= 2),
    "skipped_meal":   ("skipped a meal",                     lambda d: d.skipped_meal),
    "high_screen":    ("screen time $\\geq$ 5 h",            lambda d: d.screen_h >= 5),
    "low_steps":      ("$<$ 4000 steps",                     lambda d: d.steps < 4000),
    "slept_away":     ("slept away from home",               lambda d: ~d.slept_home),
    "pressure_drop":  ("pressure fell $\\geq$ 5 hPa vs. yesterday",
                       lambda d: d.pressure_msl_mean_hpa.diff() <= -5),
    "low_pressure":   ("pressure $<$ 1010 hPa",              lambda d: d.pressure_msl_mean_hpa < 1010),
    "weekend":        ("Saturday or Sunday",                 lambda d: d.date.dt.dayofweek >= 5),
}
# Previous-day versions of the habits that can act with a delay (TT29 lags).
LAGGED = ["high_stress", "skipped_meal", "caffeine_2plus", "low_water",
          "high_screen", "pressure_drop"]


def build_items(df):
    items = pd.DataFrame({"date": df["date"]})
    desc = {}
    for name, (text, f) in SAME_DAY.items():
        s = f(df)
        # diff() is undefined on the first day -> missing, not False
        if name == "pressure_drop":
            s = s.where(df["pressure_msl_mean_hpa"].diff().notna())
        items[name] = s
        desc[name] = text
    for name in LAGGED:
        items[name + "_prev"] = items[name].shift(1)   # day 1 has no yesterday
        desc[name + "_prev"] = desc[name] + " (previous day)"
    items["H"] = df["headache"]
    return items, desc


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "processed" / "daily_clean.csv", parse_dates=["date"])
    items, desc = build_items(df)
    items.to_csv(ROOT / "data" / "processed" / "items.csv", index=False)
    print(items.drop(columns="date").sum(numeric_only=False))
