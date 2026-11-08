"""Shared, read-only access to the existing result files for make_tables.py, make_figures.py and check_claims.py.

Nothing here trains, evaluates or writes outside paper/. Every function reads files under runs/ or results/.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
R = ROOT / "runs"

EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness", "something_else"]
EMO_LABEL = {e: e.replace("_", " ") for e in EMOTIONS}

# holdout model keys (final_selection_v3.txt) -> display names and roles
HOLDOUT_MODELS = ["R1", "NO_ATTR", "AGF_ONLY", "NO_ECSA", "WEIGHTED", "PROBE", "MLP", "R3", "R3_MF1"]
MODEL_NAME = {
    "R1": "ArtFAE-Net (R1)",
    "NO_ATTR": "$-$attributes",
    "AGF_ONLY": "AGF-only",
    "NO_ECSA": "$-$ECSA",
    "WEIGHTED": "class-weighted",
    "PROBE": "linear probe",
    "MLP": "MLP",
    "R3": "R3 (sampler+presence)",
    "R3_MF1": "R3, macro-F1 sel.$^\\dagger$",
}
MODEL_NAME_PLAIN = {k: re.sub(r"\$[^$]*\$", "", v).replace("−", "-").strip() for k, v in MODEL_NAME.items()}
MODEL_NAME_PLAIN.update({"NO_ATTR": "−attributes", "NO_ECSA": "−ECSA", "R3_MF1": "R3 (macro-F1 sel.)"})
PRIMARY = "per_seed_mean (PRIMARY contrast)"
ENSEMBLE = "ensemble (secondary, descriptive)"
METRICS = ["softCE", "KL", "Brier", "macro-F1", "mean anger+fear AP", "neg-sentiment F1"]
HYP = ["H1", "H2", "H3", "H4", "H5"]

# validation condition keys (revision_B step1 / step1 follow-up) mapped to holdout keys
VAL_TO_HOLDOUT = {"R1": "R1", "no_attr": "NO_ATTR", "agf_only": "AGF_ONLY", "no_ecsa": "NO_ECSA",
                  "weighted": "WEIGHTED", "probe100_lr1e-3": "PROBE", "mlp": "MLP", "R3": "R3"}


@lru_cache(None)
def selection():
    return json.loads((R / "final_selection_v3.txt").read_text())


@lru_cache(None)
def results():
    return json.loads((R / "final_eval_v3/results.json").read_text())


@lru_cache(None)
def composition():
    return json.loads((R / "revision_B/fresh_holdout/composition.json").read_text())


@lru_cache(None)
def csv(rel):
    return pd.read_csv(ROOT / rel)


def text(rel):
    return (ROOT / rel).read_text()


def jget(obj, path):
    """JSON path with '/' separators; integer components index lists."""
    for k in path.split("/"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def holdout_per_seed():
    return csv("runs/final_eval_v3/per_seed.csv")


def posthoc_per_seed():
    return csv("runs/final_eval_v3_posthoc/posthoc_per_seed.csv")


def val_per_seed():
    """Step 1 and follow-up validation runs, one row per condition x seed (follow-up rows win on overlap)."""
    a = csv("runs/revision_B/s1_val_per_seed.csv")
    b = csv("runs/revision_B/s1b_val_per_seed.csv")
    a = a[~a.condition.isin(b.condition.unique())]
    return pd.concat([a, b], ignore_index=True)


def tint(x, conf=0.95):
    """mean and t-interval of per-seed paired differences (df = n-1), as in revision_B s1_eval.py."""
    from scipy import stats
    x = np.asarray(x, float)
    m, s, n = x.mean(), x.std(ddof=1), len(x)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * s / np.sqrt(n)
    return m, m - h, m + h


def val_paired(cond, metric, ref="R1"):
    v = val_per_seed()
    a = v[v.condition == cond].set_index("seed")[metric]
    b = v[v.condition == ref].set_index("seed")[metric]
    return tint((a - b.loc[a.index]).values)


# ---------------------------------------------------------------- formatting
def f(x, d=4, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") or "-" in s else s


def pm(m, s, d=4):
    return f"{f(m, d)} $\\pm$ {f(s, d)}"


def ci(lo, hi, d=4):
    return f"[{f(lo, d, True)}, {f(hi, d, True)}]"


def n(x):
    return f"{int(x):,}".replace(",", "{,}")


def pval(p):
    return f"{p:.4f}"
