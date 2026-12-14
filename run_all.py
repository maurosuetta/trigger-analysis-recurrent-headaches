"""Runs the whole analysis: clean -> items -> rules and tests -> figures and table.

Usage:  python run_all.py
Outputs go to data/processed/, results/, figures/ and report/table_rules.tex.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from clean import clean
from features import build_items
from rules import single_rules, pair_rules, numeric_tests
from figures import timeline, stress_rate, latex_table


def main():
    df, log = clean()
    items, desc = build_items(df)
    items.to_csv(ROOT / "data" / "processed" / "items.csv", index=False)

    single = single_rules(items, desc)
    # Apriori: a pair can only be frequent if both items are, so the candidate
    # pairs are built from every item that passed MIN_DAYS (support pruning only).
    pairs = pair_rules(items, desc, single["item"].tolist())
    numeric = numeric_tests(df)

    res = ROOT / "results"
    single.to_csv(res / "rules_single.csv", index=False)
    pairs.to_csv(res / "rules_pairs.csv", index=False)
    numeric.to_csv(res / "numeric_tests.csv", index=False)

    timeline(df)
    stress_rate(df)
    latex_table(single, pairs, ROOT / "report" / "table_rules.tex")

    cols = ["item", "days_X", "days_XH", "confidence", "lift", "p", "q"]
    print("\n".join(log))
    print(f"\nDays: {len(df)}, headache days: {int(df.headache.sum())} "
          f"({df.headache.mean():.1%})\n")
    print("Single-item rules X => headache\n", single[cols].round(3).to_string(index=False))
    print("\nTop pairs\n", pairs[cols].head(6).round(3).to_string(index=False))
    print("\nRaw values, headache vs no headache (Mann-Whitney)\n",
          numeric.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
