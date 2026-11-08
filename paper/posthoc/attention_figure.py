"""Qualitative ECSA attention figure (visualization only; faithfulness not evaluated). VALIDATION paintings only.

Model: the holdout R1, L/14 seed 42 (runs/revision_B/step1/R1_s42, softCE-selected), on the cached features
features_l14/val; the checkpoint must reproduce its saved val logits (max |diff| < 1e-4) before use.
Selection rule (deterministic): validation artworks with a unique top human emotion, a creation year <= 1899 in the
WikiArt slug (public domain), and >= 5 votes; for each of six emotions (contentment, awe, fear, sadness, amusement,
excitement), the artwork with the highest human top-vote share, ties broken by painting name. Every selected
painting is checked not to be in the fresh holdout.
Display: the image is shown as CLIP sees it (shortest side 336, centre crop 336); the ECSA map of the model's top
predicted emotion (9 x 49 softmax over the 7x7-pooled patch grid) is bilinearly upsampled to 336 x 336.
Writes paper/figures/fig6_attention.{pdf,png} and paper/posthoc/out/attention_selection.csv.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/revision_B/code"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import eval_holdout as E  # noqa: E402
from artfae.features.aesthetic import normalize  # noqa: E402
from common import EMOTIONS, softmax  # noqa: E402

RUN = "runs/revision_B/step1/R1_s42"
WANT = ["contentment", "awe", "fear", "sadness", "amusement", "excitement"]
OUTF = ROOT / "paper/figures"
OUTD = Path(__file__).resolve().parent / "out"
YEAR = re.compile(r"-(1[0-8]\d\d)(?:-\d+)?$")
SHORT = {"amusement": "amu", "awe": "awe", "contentment": "con", "excitement": "exc", "anger": "ang",
         "disgust": "dis", "fear": "fea", "sadness": "sad", "something_else": "s.e."}


def load_image(path):
    """Copy of artfae_balance.extract_features.load_image (that module imports transformers at load time)."""
    with Image.open(path) as im:
        im.draft("RGB", (512, 512))
        return ImageOps.exif_transpose(im).convert("RGB")


def crop336(path):
    im = load_image(ROOT / path) if not isinstance(path, Image.Image) else path
    w, h = im.size
    s = 336 / min(w, h)
    im = im.resize((max(336, round(w * s)), max(336, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 336) // 2, (h - 336) // 2
    return np.asarray(im.crop((l, t, l + 336, t + 336)))


def main():
    OUTD.mkdir(exist_ok=True)
    val = pd.read_csv(ROOT / "data/artemis_balanced/val.csv")
    hold = set(pd.read_csv(ROOT / json.loads((ROOT / "runs/final_selection_v3.txt").read_text())
                           ["HOLDOUT"]["manifest"]).painting)
    val["year"] = val.painting.map(lambda s: int(m.group(1)) if (m := YEAR.search(s)) else np.nan)
    val["share"] = val[[f"p_{e}" for e in EMOTIONS]].max(1)
    c = val[val.unique_top.astype(bool) & (val.year <= 1899) & (val.n_votes >= 5)]
    picks = []
    for e in WANT:
        d = c[c.top_emotion == e].sort_values(["share", "painting"], ascending=[False, True])
        picks.append(d.index[0])
    sel = val.loc[picks].copy()
    assert not set(sel.painting) & hold, "a selected painting is in the holdout"

    dev = torch.device("cpu")
    model, norm = E.load_run(RUN, dev)
    vs = E.load_rows(val, ROOT / "features_l14/val", np.arange(len(val)), dev)
    dv = np.abs(E.logits(model, norm, vs) - np.load(ROOT / RUN / "val_logits.npy")).max()
    assert dv < 1e-4, dv
    s = E.load_rows(val, ROOT / "features_l14/val", np.array(picks), dev)
    a = torch.from_numpy(normalize(s["raw_attrs"], norm))
    with torch.no_grad():
        z, maps = model(s["g"].float(), a.float(), s["t"].float(), s["p"].float(), return_attention=True)
    p = softmax(z.numpy().astype(np.float64))
    maps = maps.numpy()
    rec = []
    fig, axs = plt.subplots(3, len(picks), figsize=(7.2, 4.6), gridspec_kw={"height_ratios": [1, 1, 0.75]})
    for j, (i, row) in enumerate(sel.iterrows()):
        img = crop336(row.image_path)
        k = int(p[j].argmax())
        m = torch.from_numpy(maps[j, k].reshape(1, 1, 7, 7))
        up = TF.interpolate(m, size=(336, 336), mode="bilinear", align_corners=False)[0, 0].numpy()
        axs[0, j].imshow(img); axs[0, j].axis("off")
        title = row.painting.split("_")[0].replace("-", " ").title()
        axs[0, j].set_title(f"{title}\n({int(row.year)})", fontsize=5.5)
        axs[1, j].imshow(img.mean(2), cmap="gray", vmin=0, vmax=255)
        axs[1, j].imshow(up, cmap="gray_r", alpha=0.55, extent=(0, 336, 336, 0))
        axs[1, j].contour(up, levels=[np.quantile(up, 0.8)], colors="k", linewidths=0.6)
        axs[1, j].axis("off")
        axs[1, j].set_title(f"ECSA map: {EMOTIONS[k].replace('_', ' ')}", fontsize=5.5)
        x = np.arange(9)
        y = row[[f"p_{e}" for e in EMOTIONS]].to_numpy(float)
        axs[2, j].bar(x - 0.2, y, 0.4, color="w", ec="k", lw=0.4, label="human votes")
        axs[2, j].bar(x + 0.2, p[j], 0.4, color="0.3", ec="k", lw=0.4, label="predicted")
        axs[2, j].set_xticks(x); axs[2, j].set_xticklabels([SHORT[e] for e in EMOTIONS], rotation=90, fontsize=4.5)
        axs[2, j].tick_params(axis="y", labelsize=4.5, length=1.5); axs[2, j].set_ylim(0, 1)
        for sp in ("top", "right"):
            axs[2, j].spines[sp].set_visible(False)
        rec.append({"painting": row.painting, "year": int(row.year), "human_top": row.top_emotion,
                    "human_top_share": float(row.share), "n_votes": int(row.n_votes),
                    "pred_top": EMOTIONS[k], "pred_top_p": float(p[j, k]),
                    "map_max": float(maps[j, k].max()), "map_min": float(maps[j, k].min())})
    axs[2, 0].legend(fontsize=4.5, loc="upper right", frameon=False)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUTF / f"fig6_attention.{ext}", dpi=220, bbox_inches="tight")
    pd.DataFrame(rec).to_csv(OUTD / "attention_selection.csv", index=False)
    print(pd.DataFrame(rec).to_string(), "\nval repro max |diff|", dv)


if __name__ == "__main__":
    main()
