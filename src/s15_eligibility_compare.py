"""Stage 15: how the 258 edited (counterfactual-eligible) TrashNet test images compare with the 120 excluded ones.

For every T-orig model, accuracy on the ORIGINAL test images is compared between the two subsets, raw and
standardised to the full test set's class mix (so the comparison is not driven by cardboard and paper being
over-represented among the exclusions). 95% CIs: 10,000 grouped bootstrap resamples over duplicate groups.
Also reports object size and crop loss of each subset.

  python -m src.s15_eligibility_compare  -> results/eligibility_comparison.csv, results/eligibility_comparison.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import CLASSES, CLS2IDX, RESULTS, WORK
from .stats import boot_stat, ci

B = 10_000
SEEDS = (0, 1, 2)
MODELS = [("Color SVM", "svm_hist", False), ("SIFT SVM", "svm_sift", False), ("ResNet-18 (PF)", "cnn", True),
          ("ResNet-18 (FT)", "resnet18_ft", True), ("MobileNetV3-L", "mobilenet_v3", True), ("Swin-T", "swin_t", True)]


def test_table():
    sp = pd.read_csv(WORK / "split.csv")
    te = sp[sp.split == "test"].reset_index(drop=True)                     # order of the tn_test predictions
    poly = pd.read_csv(WORK / "poly6_table.csv").set_index("id")
    te = te.join(poly[["poly_status", "poly_area", "poly_crop_loss", "poly_strip", "cf_eligible"]], on="id")
    te["cf_eligible"] = te.cf_eligible.fillna(False).astype(bool)
    return te


def predictions(key, neural, rep):
    if neural:
        f = lambda s: np.load(RESULTS / "preds" / f"{key}_orig_s{s}.npz")["tn_test"]
        p = np.mean([f(s) for s in SEEDS], 0) if rep == "ens" else f(rep)
    else:
        p = np.load(RESULTS / "preds" / f"{key}_orig_d0.npz")["tn_test"]
    return p if p.ndim == 1 else p.argmax(1)


def compare(correct, elig, y, groups):
    """Raw and class-standardised accuracy of eligible vs excluded images, with grouped-bootstrap CIs."""
    std_w = np.bincount(y, minlength=len(CLASSES)) / len(y)                 # full test-set class mix
    onehot = np.eye(len(CLASSES))[y]

    def stats(w):
        w = np.atleast_2d(w)
        out = []
        for m in (elig, ~elig):
            wm = w * m
            raw = (wm @ correct) / wm.sum(1)
            per = (wm * correct) @ onehot / np.maximum(wm @ onehot, 1e-12)  # per-class accuracy
            present = (wm @ onehot) > 0
            std = (per * std_w * present).sum(1) / (std_w * present).sum(1)
            out += [raw, std]
        e_raw, e_std, x_raw, x_std = out
        return np.stack([e_raw, x_raw, e_raw - x_raw, e_std, x_std, e_std - x_std], 1)

    point = stats(np.ones(len(y)))[0]
    draws = boot_stat(stats, groups, B, seed=11)
    lo, hi = ci(draws)
    keys = ["acc_eligible", "acc_excluded", "diff", "std_acc_eligible", "std_acc_excluded", "std_diff"]
    row = {k: float(point[i]) for i, k in enumerate(keys)}
    row.update({f"{k}_lo": float(lo[i]) for i, k in enumerate(keys)})
    row.update({f"{k}_hi": float(hi[i]) for i, k in enumerate(keys)})
    return row


def main():
    te = test_table()
    y, groups, elig = te.cls.map(CLS2IDX).values, te.group.values, te.cf_eligible.values
    rows = []
    for name, key, neural in MODELS:
        for rep in (["ens", *SEEDS] if neural else [0]):
            correct = (predictions(key, neural, rep) == y).astype(float)
            rows.append(dict(model=name, rep=str(rep), n_eligible=int(elig.sum()), n_excluded=int((~elig).sum()),
                             **compare(correct, elig, y, groups)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "eligibility_comparison.csv", index=False)

    comp = pd.crosstab(te.cls, te.cf_eligible).rename(columns={True: "eligible", False: "excluded"})
    area = te[te.poly_status == "matched"].groupby("cf_eligible").poly_area.median()
    loss = te[te.poly_status == "matched"].groupby("cf_eligible").poly_crop_loss.median()
    summary = {
        "class_counts": comp.loc[CLASSES].to_dict(orient="index"),
        "median_object_area": {"eligible": float(area[True]), "excluded_with_polygon": float(area[False])},
        "median_crop_loss": {"eligible": float(loss[True]), "excluded_with_polygon": float(loss[False])},
        "ensembles_and_svms": df[df.rep.isin(["ens", "0"]) & ~(df.model.str.contains("ResNet|Mobile|Swin") &
                                                               (df.rep == "0"))].to_dict(orient="records"),
        "seed_diff_range": {m: [float(g["diff"].min()), float(g["diff"].max())]
                            for m, g in df[df.rep.isin(["0", "1", "2"]) & df.model.str.contains("ResNet|Mobile|Swin")]
                            .groupby("model")},
    }
    json.dump(summary, open(RESULTS / "eligibility_comparison.json", "w"), indent=1)
    show = df[["model", "rep", "acc_eligible", "acc_excluded", "diff", "diff_lo", "diff_hi", "std_diff", "std_diff_lo",
               "std_diff_hi"]]
    print(comp.loc[CLASSES].T.to_string()); print(area.to_string()); print(loss.to_string())
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
