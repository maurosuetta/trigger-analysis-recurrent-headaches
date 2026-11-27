"""Step 4 - Black-and-white figures and the LaTeX table for the report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def timeline(df):
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    ax.bar(df.date, df.intensity, width=0.8, color="black", label="headache intensity (1-5)")
    ax.step(df.date, df.stress, where="mid", color="0.55", lw=1.1, label="stress (1-5)")
    ax.set_ylim(0, 5.5)
    ax.set_yticks(range(0, 6))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(loc="upper center", fontsize=6.5, frameon=False, ncol=2,
              bbox_to_anchor=(0.5, -0.17), handlelength=1.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig1_timeline.pdf")
    plt.close(fig)


def stress_rate(df):
    g = df.groupby("stress").headache.agg(["mean", "size", "sum"])
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    ax.bar(g.index, g["mean"], color="0.8", edgecolor="black", lw=0.6, width=0.65)
    for s, row in g.iterrows():
        y = row["mean"] + 0.04
        if abs(y - df.headache.mean()) < 0.09:      # keep the label off the dashed line
            y = df.headache.mean() + 0.04
        ax.text(s, y, f"{int(row['sum'])}/{int(row['size'])}", ha="center", fontsize=6.5)
    ax.axhline(df.headache.mean(), color="black", ls="--", lw=0.7)
    ax.text(2.33, df.headache.mean() + 0.04, f"overall rate ({df.headache.mean():.0%})", fontsize=6.5)
    ax.set_xlabel("stress that day (1 = calm, 5 = very stressed)")
    ax.set_ylabel("share of days\nwith headache")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(g.index.astype(int))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig2_stress_rate.pdf")
    plt.close(fig)


def latex_table(single, pairs, path):
    """Rules table: chosen single items (ranked by lift) plus the two best pairs."""
    pretty = {
        "skipped_meal": "Skipped a meal", "poor_sleep": "Sleep quality $\\leq$ 5",
        "low_water": "Water $\\leq$ 2 glasses", "high_stress": "Stress $\\geq$ 4",
        "caffeine_2plus": "Caffeine $\\geq$ 2 cups", "low_pressure": "Pressure $<$ 1010 hPa",
        "pressure_drop": "Pressure drop $\\geq$ 5 hPa", "short_sleep": "Slept $<$ 6.5 h",
        "high_stress_prev": "Stress $\\geq$ 4 yesterday", "weekend": "Weekend",
        "low_steps": "$<$ 4000 steps", "high_screen": "Screen $\\geq$ 5 h",
    }
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Rule $X \Rightarrow H$ & days & conf. & lift & $q$ \\", r"\midrule"]
    for _, r in single[single["item"].isin(pretty)].iterrows():
        lines.append(f"{pretty[r['item']]} & {r.days_XH}/{r.days_X} & {r.confidence:.2f} "
                     f"& {r.lift:.2f} & {r.q:.3f} \\\\")
    lines.append(r"\midrule")
    pair_names = {"poor_sleep & high_stress": "Stress $\\geq$ 4 $\\wedge$ sleep q. $\\leq$ 5",
                  "high_stress & caffeine_2plus": "Stress $\\geq$ 4 $\\wedge$ caffeine $\\geq$ 2"}
    for _, r in pairs[pairs["item"].isin(pair_names)].iterrows():
        lines.append(f"{pair_names[r['item']]} & {r.days_XH}/{r.days_X} & {r.confidence:.2f} "
                     f"& {r.lift:.2f} & {r.q:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
