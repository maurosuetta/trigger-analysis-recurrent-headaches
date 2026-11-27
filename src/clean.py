"""Step 1 - Cleaning.

Reads the raw Google Form export and turns it into one clean row per day.
Every fix is driven by an explicit validity rule (TT04: data validity criteria)
and is written to results/validity_report.txt so it can be audited.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
START, END = pd.Timestamp("2026-10-19"), pd.Timestamp("2026-12-05")

RENAME = {
    "Date": "date",
    "Bedtime last night": "bedtime",
    "Wake time this morning": "wake",
    "Sleep quality": "sleep_quality",
    "Did you have a headache today?": "headache",
    "Intensity": "intensity",
    "When did it start?": "onset",
    "Location": "location",
    "Painkiller": "painkiller",
    "Glasses of water": "water",
    "Cups of caffeine": "caffeine",
    "Skipped a meal?": "skipped_meal",
    "Stress today": "stress",
    "Screen time today (hours)": "screen_h",
    "Slept in Home?": "slept_home",
    "Steps": "steps",
}


def parse_clock(value):
    """Return hours as a float from strings like '23:20:00', '6:10:00' or '8'."""
    parts = str(value).strip().split(":")
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    return h + m / 60


def bedtime_to_24h(h):
    """The first form entries used a 12-hour clock ('10:50' meant 22:50).

    Validity rule: a bedtime must lie between 21:00 and 03:00.
    - 9 <= h < 12  -> evening written in 12-hour format, add 12
    - 12 <= h < 13 -> '12:xx' means just after midnight, i.e. 0:xx
    - otherwise the value is already valid (21-23 h or 0-3 h)
    """
    if 9 <= h < 12:
        return h + 12
    if 12 <= h < 13:
        return h - 12
    return h


def clean():
    log = []
    df = pd.read_csv(RAW / "headache_log.csv").rename(columns=RENAME)
    df = df.drop(columns=["Marca temporal"])

    # Mandatory constraint: a row without a date is not a day.
    n0 = len(df)
    df = df.dropna(subset=["date"])
    log.append(f"Dropped {n0 - len(df)} empty row(s).")

    # Range constraint on dates: the study window is 19 Oct - 5 Dec 2026.
    d = pd.to_datetime(df["date"], dayfirst=True)
    bad = ~d.between(START, END)
    for raw in df.loc[bad, "date"]:
        log.append(f"Date '{raw}' outside the study window: year typo, set to 2026.")
    d[bad] = d[bad].apply(lambda x: x.replace(year=2026))
    df["date"] = d

    # Unique constraint: one row per day; every day present.
    assert df["date"].is_unique, "duplicate days"
    missing = pd.date_range(START, END).difference(df["date"])
    log.append(f"Missing days after fixing years: {len(missing)}.")
    df = df.sort_values("date").reset_index(drop=True)

    # Bedtime / wake time.
    raw_bed = df["bedtime"].apply(parse_clock)
    df["bed_h"] = raw_bed.apply(bedtime_to_24h)
    n_fix = int((raw_bed != df["bed_h"]).sum())
    log.append(f"Converted {n_fix} bedtime(s) from 12-hour to 24-hour clock.")
    df["wake_h"] = df["wake"].apply(parse_clock)
    n_short = int(df["wake"].astype(str).str.count(":").eq(0).sum())
    log.append(f"Read {n_short} wake time(s) given as a bare hour (e.g. '8') as h:00.")

    # Derived: sleep duration in hours (bedtime before midnight wraps around).
    df["sleep_h"] = (df["wake_h"] - df["bed_h"]) % 24
    # Bedtime expressed on a continuous scale (22.5 = 22:30, 24.5 = 00:30).
    df["bed_cont"] = df["bed_h"].where(df["bed_h"] >= 12, df["bed_h"] + 24)

    # Set-membership constraint on yes/no answers -> booleans.
    for c in ["headache", "skipped_meal", "slept_home"]:
        assert set(df[c].unique()) <= {"Yes", "No"}, c
        df[c] = df[c].eq("Yes")

    # Cross-field constraint: intensity is given if and only if there was a headache.
    assert (df["headache"] == df["intensity"].notna()).all()
    df["intensity"] = df["intensity"].fillna(0).astype(int)

    # Range constraints on scales.
    assert df["sleep_quality"].between(1, 10).all()
    assert df["stress"].between(1, 5).all()
    assert df["intensity"].between(0, 5).all()

    # Missing entries (one day: 8 Nov had no water, caffeine or screen time).
    # Treated as missing completely at random (I simply forgot) and imputed
    # with my own median, so the day is not lost for the other variables.
    for c in ["water", "caffeine", "screen_h"]:
        n = int(df[c].isna().sum())
        if n:
            med = df[c].median()
            df[c] = df[c].fillna(med)
            log.append(f"Imputed {n} missing '{c}' with the median ({med}).")

    # Weather (Open-Meteo archive, La Garriga) - integration by date.
    w = pd.read_csv(RAW / "weather_la_garriga.csv", parse_dates=["date"])
    df = df.merge(w, on="date", how="left", validate="one_to_one")
    assert df["pressure_msl_mean_hpa"].notna().all()

    keep = ["date", "headache", "intensity", "onset", "location", "painkiller",
            "bed_h", "bed_cont", "wake_h", "sleep_h", "sleep_quality", "water",
            "caffeine", "skipped_meal", "stress", "screen_h", "slept_home",
            "steps", "temp_mean_c", "pressure_msl_mean_hpa"]
    df = df[keep]
    df.to_csv(ROOT / "data" / "processed" / "daily_clean.csv", index=False)
    (ROOT / "results" / "validity_report.txt").write_text("\n".join(log) + "\n")
    return df, log


if __name__ == "__main__":
    out, log = clean()
    print("\n".join(log))
    print(out.describe().T.round(2))
