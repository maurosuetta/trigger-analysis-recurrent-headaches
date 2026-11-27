"""Step 3 - Association rules  X => H  and their significance.

For every item X (and pairs of items) we compute, over the days where X is known:
  support    sup(X u H) = n_XH / n
  confidence conf(X => H) = n_XH / n_X          = P(H | X)
  lift       conf(X => H) / sup(H)              (TT12)
and a one-sided Fisher exact test on the 2x2 table (X, not X) x (H, not H):
the probability of seeing at least n_XH headache days among the n_X days with X
if X and H were independent. Because many items are tested, p-values are
corrected with Benjamini-Hochberg (false discovery rate), giving q-values.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
MIN_DAYS = 3          # an item must occur on at least 3 days to be tested


def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


def rule(x, h):
    """Measures of the rule x => h; x, h boolean arrays (NaN rows removed)."""
    ok = x.notna()
    x, h = x[ok].astype(bool), h[ok].astype(bool)
    n, n_x, n_h = len(x), int(x.sum()), int(h.sum())
    n_xh = int((x & h).sum())
    table = [[n_xh, n_x - n_xh], [n_h - n_xh, n - n_x - n_h + n_xh]]
    p = fisher_exact(table, alternative="greater")[1]
    conf = n_xh / n_x if n_x else np.nan
    base = n_h / n
    return dict(n=n, days_X=n_x, days_XH=n_xh, support=n_xh / n,
                confidence=conf, base_rate=base, lift=conf / base, p=p)


def single_rules(items, desc):
    rows = []
    for c in desc:
        if items[c].sum() >= MIN_DAYS:
            rows.append(dict(item=c, description=desc[c], **rule(items[c], items["H"])))
    out = pd.DataFrame(rows)
    out["q"] = bh(out["p"])
    return out.sort_values(["lift", "p"], ascending=[False, True]).reset_index(drop=True)


def pair_rules(items, desc, keep):
    rows = []
    for a, b in combinations(keep, 2):
        x = items[a].astype("boolean") & items[b].astype("boolean")
        if x.sum() >= MIN_DAYS:
            rows.append(dict(item=f"{a} & {b}", **rule(x.astype(float).where(x.notna()), items["H"])))
    out = pd.DataFrame(rows)
    out["q"] = bh(out["p"])
    return out.sort_values(["lift", "p"], ascending=[False, True]).reset_index(drop=True)


def numeric_tests(df):
    """Cut-off-free check: Mann-Whitney U on the raw values, headache vs no headache."""
    rows = []
    for c in ["stress", "sleep_h", "sleep_quality", "water", "caffeine",
              "screen_h", "steps", "pressure_msl_mean_hpa"]:
        a, b = df.loc[df.headache, c], df.loc[~df.headache, c]
        rows.append(dict(variable=c, mean_headache=a.mean(), mean_no_headache=b.mean(),
                         p=mannwhitneyu(a, b, alternative="two-sided").pvalue))
    out = pd.DataFrame(rows)
    out["q"] = bh(out["p"])
    return out
