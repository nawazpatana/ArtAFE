"""POST HOC. Empirical check of the weighted-objective optimum on the saved VALIDATION logits (no model is run).

Minimising E[-sum_c w_c y_c log p_c] over the simplex gives p*_c = w_c y_c / sum_k w_k y_k for every artwork. We
compare the class-weighted models' predicted class mass with the mass of p*, and the shift weighting causes
(weighted model vs R1, same seed) with the shift p* predicts (p* vs y).
Inputs: runs/revision_B/step1/{weighted,R1}_s42..46/val_logits.npy, the weights in weighted_s*/config.json,
data/artemis_balanced/val.csv (p_* vote shares, same row order as features_l14/val).
Writes paper/posthoc/out/pstar.json and pstar_classes.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
EM = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness", "something_else"]
EPS = 1e-12
SEEDS = [42, 43, 44, 45, 46]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    OUT.mkdir(exist_ok=True)
    y = pd.read_csv(ROOT / "data/artemis_balanced/val.csv")[[f"p_{e}" for e in EM]].to_numpy(np.float64)
    w = np.array(json.loads((ROOT / "runs/revision_B/step1/weighted_s42/config.json").read_text())["class_weights"])
    for s in SEEDS[1:]:
        assert np.allclose(w, json.loads((ROOT / f"runs/revision_B/step1/weighted_s{s}/config.json").read_text())
                           ["class_weights"])
    ps = (w * y) / (w * y).sum(1, keepdims=True)
    m_y, m_ps = y.mean(0), ps.mean(0)
    kl_opt = float((y * (np.log(y + EPS) - np.log(ps + EPS))).sum(1).mean())  # softCE cost of the exact optimum
    rows, per_seed = [], []
    for s in SEEDS:
        pw = softmax(np.load(ROOT / f"runs/revision_B/step1/weighted_s{s}/val_logits.npy").astype(np.float64))
        pr = softmax(np.load(ROOT / f"runs/revision_B/step1/R1_s{s}/val_logits.npy").astype(np.float64))
        m_w, m_r = pw.mean(0), pr.mean(0)
        obs = np.log(m_w / m_r)            # observed log mass shift caused by weighting
        pred = np.log(m_ps / m_y)          # shift p* predicts
        ce_w = -(y * np.log(pw + EPS)).sum(1).mean()
        ce_r = -(y * np.log(pr + EPS)).sum(1).mean()
        per_seed.append({"seed": s, "pearson_logshift": float(np.corrcoef(obs, pred)[0, 1]),
                         "slope_logshift": float(np.polyfit(pred, obs, 1)[0]),
                         "mean_abs_mass_err_weighted_vs_pstar": float(np.abs(m_w - m_ps).mean()),
                         "mean_abs_mass_err_weighted_vs_y": float(np.abs(m_w - m_y).mean()),
                         "delta_softCE_weighted_minus_R1": float(ce_w - ce_r),
                         "argmax_agree_weighted_vs_pstar": float((pw.argmax(1) == ps.argmax(1)).mean()),
                         "argmax_agree_R1_vs_pstar": float((pr.argmax(1) == ps.argmax(1)).mean())})
        for c, e in enumerate(EM):
            rows.append({"seed": s, "emotion": e, "w": w[c], "mass_y": m_y[c], "mass_pstar": m_ps[c],
                         "mass_R1": m_r[c], "mass_weighted": m_w[c], "logshift_pred": pred[c], "logshift_obs": obs[c]})
    d = pd.DataFrame(per_seed)
    cls = pd.DataFrame(rows)
    cls.to_csv(OUT / "pstar_classes.csv", index=False)
    agg = cls.groupby("emotion", sort=False)[["w", "mass_y", "mass_pstar", "mass_R1", "mass_weighted",
                                              "logshift_pred", "logshift_obs"]].mean()
    res = {"note": "POST HOC; validation set (n = %d); saved logits only" % len(y),
           "n_val": len(y), "weights": dict(zip(EM, map(float, w))),
           "softCE_cost_of_exact_optimum_KL_y_pstar": kl_opt,
           "per_seed": d.to_dict("records"),
           "mean_over_seeds": {k: float(d[k].mean()) for k in d.columns if k != "seed"},
           "sd_over_seeds": {k: float(d[k].std(ddof=1)) for k in d.columns if k != "seed"},
           "class_mass_mean_over_seeds": agg.reset_index().to_dict("records")}
    (OUT / "pstar.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("softCE_cost_of_exact_optimum_KL_y_pstar", "mean_over_seeds",
                                           "sd_over_seeds")}, indent=1))
    print(agg.round(4))


if __name__ == "__main__":
    main()
