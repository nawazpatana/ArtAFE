"""POST HOC, NOT PRE-REGISTERED. Reference baselines on the frozen Phase C holdout (requested 2026-11-04 for the
manuscript, section 6.7). Descriptive only: no tests, no decisions, nothing added to runs/final_eval_v3.

Baselines
  CONST  constant predictor = mean vote distribution of the 43K training set (data/artemis_balanced/train.csv)
  B5     existing L/14 B5 concatenation baseline, softCE-selected (runs/revision_B/step1/B5_s42..46)
Metrics: eval_holdout.stat_vec (the pre-registered definitions: softCE, KL, Brier, macro-F1, mean anger+fear AP,
negative-sentiment F1) plus softCE/KL on unique-top vs tied artworks (as posthoc_holdout_metrics.py).
Checks before scoring: holdout manifest and feature hashes equal those pinned in runs/final_selection_v3.txt; every
B5 checkpoint reproduces its saved val logits (max |diff| < 1e-4), as eval_holdout.py requires of every model.
Writes runs/final_eval_v3_posthoc/baselines/ (create-once). R1 values for comparison are read from
runs/final_eval_v3/per_seed.csv (read-only).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/revision_B/code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import eval_holdout as E  # noqa: E402  (main() is guarded; importing runs nothing)
from common import EMOTIONS, EPS, F, softmax  # noqa: E402

OUT = ROOT / "runs/final_eval_v3_posthoc/baselines"
B5_RUNS = [f"runs/revision_B/step1/B5_s{s}" for s in (42, 43, 44, 45, 46)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def split_ce(p, tg):
    lp = np.log(p + EPS)
    ce = -(tg.y * lp).sum(1)
    kl = (tg.y * (np.log(tg.y + EPS) - lp)).sum(1)
    u = tg.uniq
    return {"softCE unique-top": ce[u].mean(), "softCE tied": ce[~u].mean(),
            "KL unique-top": kl[u].mean(), "KL tied": kl[~u].mean()}


def main():
    sel = json.loads((ROOT / "runs/final_selection_v3.txt").read_text())
    H = sel["HOLDOUT"]
    bad = [f for f, h in H["sha256"].items() if sha(ROOT / f) != h]
    if bad:
        sys.exit(f"holdout files differ from the pinned hashes: {bad}")
    OUT.mkdir(parents=True, exist_ok=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = ROOT / H["manifest"]
    hold_df = pd.read_csv(man)
    val_df = pd.read_csv(ROOT / "data/artemis_balanced/val.csv")
    hs = E.load_rows(hold_df, ROOT / H["features"], np.arange(len(hold_df)), dev)
    vs = E.load_rows(val_df, ROOT / "features_l14/val", np.arange(len(val_df)), dev)
    tg = F.Targets(man)
    idx = np.arange(len(hold_df))
    rows = []

    train = pd.read_csv(ROOT / "data/artemis_balanced/train.csv")
    prior = train[[f"p_{e}" for e in EMOTIONS]].to_numpy(np.float64).mean(0)
    p = np.tile(prior, (len(hold_df), 1))
    rows.append({"model": "CONST", "run": "mean 43K-train vote distribution", "val_repro_max_abs_diff": np.nan,
                 **dict(zip(E.METRICS, E.stat_vec(p, tg, idx))), **split_ce(p, tg)})
    for run in B5_RUNS:
        model, norm = E.load_run(run, dev)
        dv = float(np.abs(E.logits(model, norm, vs) - np.load(ROOT / run / "val_logits.npy")).max())
        if dv >= 1e-4:
            sys.exit(f"{run} does not reproduce its val logits (max |diff| {dv:.2e})")
        z = E.logits(model, norm, hs)
        np.save(OUT / f"B5_{Path(run).name}_holdout_logits.npy", z)
        p = softmax(z)
        rows.append({"model": "B5", "run": run, "val_repro_max_abs_diff": dv,
                     **dict(zip(E.METRICS, E.stat_vec(p, tg, idx))), **split_ce(p, tg)})
        print(run, "scored", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baselines_per_seed.csv", index=False)
    r1 = pd.read_csv(ROOT / "runs/final_eval_v3/per_seed.csv")
    r1 = r1[r1.model.isin(["R1", "PROBE"])]
    summ = {}
    for m, d in pd.concat([df, r1]).groupby("model", sort=False):
        summ[m] = {k: [float(d[k].mean()), float(d[k].std(ddof=1)) if len(d) > 1 else None] for k in E.METRICS}
    summ["prior_43k_train"] = dict(zip(EMOTIONS, map(float, prior)))
    summ["note"] = ("POST HOC, not pre-registered; descriptive. R1 and PROBE rows copied from "
                    "runs/final_eval_v3/per_seed.csv for comparison.")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
