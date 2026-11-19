"""Compare the pipeline against the two clinical references.

1. device  - image-derived thickness vs the device thickness map / ETDRS values
             CSV columns: subject_id, eye, visit, location (foveal|ST), device_thickness_um
             -> Pearson r, mean bias, 95% limits of agreement, MAE, Bland-Altman plot

2. graders - model predictions vs each fellow's grading
             CSV columns: subject_id, eye, visit, location, <one column per grader>
             with values normal / thinning (or 0 / 1)
             -> accuracy, sensitivity, specificity, Cohen's kappa per grader,
                and kappa between graders

`make templates` writes empty CSVs in the expected format.

Usage:
    python -m scd_oct.agreement device  --features results/features.csv --device-csv device.csv --out-dir results/agreement
    python -m scd_oct.agreement graders --predictions results/models/oof_predictions.csv --graders-csv graders.csv \
        --segment fovea_both_eyes --model random_forest --out-dir results/agreement
    python -m scd_oct.agreement templates --index results/index.csv --out-dir data/templates
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

KEY = ["subject_id", "eye", "visit", "location"]


def _norm_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["subject_id"] = df["subject_id"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    df["eye"] = df["eye"].str.upper().str.strip()
    df["visit"] = df["visit"].str.lower().str.strip()
    df["location"] = df["location"].str.strip().replace({"fovea": "foveal", "st": "ST", "Foveal": "foveal"})
    return df


def _binary(s: pd.Series) -> pd.Series:
    m = {"thinning": 1, "abnormal": 1, "1": 1, "yes": 1, "normal": 0, "0": 0, "no": 0}
    return s.astype(str).str.lower().str.strip().map(m)


def cmd_device(args) -> int:
    f = pd.read_csv(args.features)
    f = f[(f.vendor_detected == "heidelberg") & f.qc_pass].rename(columns={"visit_matched": "visit_key"})
    f["visit"] = f["visit_key"]
    d = _norm_keys(pd.read_csv(args.device_csv))
    m = f.merge(d, on=KEY, how="inner").dropna(subset=["roi_thick", "device_thickness_um"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for loc, g in m.groupby("location"):
        diff = g.roi_thick - g.device_thickness_um
        r, p = pearsonr(g.roi_thick, g.device_thickness_um) if len(g) > 2 else (np.nan, np.nan)
        out.append({"location": loc, "n": len(g), "pearson_r": r, "p": p,
                    "bias_um": diff.mean(), "loa_low": diff.mean() - 1.96 * diff.std(),
                    "loa_high": diff.mean() + 1.96 * diff.std(), "mae_um": diff.abs().mean()})
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mean = (g.roi_thick + g.device_thickness_um) / 2
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(mean, diff, s=12)
        for v in (diff.mean(), diff.mean() - 1.96 * diff.std(), diff.mean() + 1.96 * diff.std()):
            ax.axhline(v, ls="--", lw=0.8, color="gray")
        ax.set_xlabel("mean thickness (um)")
        ax.set_ylabel("pipeline - device (um)")
        ax.set_title(f"Bland-Altman, {loc} (n={len(g)})")
        fig.tight_layout()
        fig.savefig(args.out_dir / f"bland_altman_{loc}.png", dpi=120)
        plt.close(fig)
    res = pd.DataFrame(out)
    res.to_csv(args.out_dir / "device_agreement.csv", index=False)
    m.to_csv(args.out_dir / "device_pairs.csv", index=False)
    print(res.round(3).to_string(index=False))
    return 0


def cmd_graders(args) -> int:
    p = pd.read_csv(args.predictions)
    p = p[(p.segment == args.segment) & (p.model == args.model) & (p.scheme == args.scheme) & (p.duplication == args.duplication)]
    p = p.rename(columns={"visit_matched": "visit"})
    gr = _norm_keys(pd.read_csv(args.graders_csv))
    graders = [c for c in gr.columns if c not in KEY]
    for c in graders:
        gr[c] = _binary(gr[c])
    on = ["subject_id", "eye", "visit"] + (["location"] if "location" in p.columns else [])
    if "location" not in p.columns:
        loc = {"fovea_both_eyes": "foveal", "ST_both_eyes": "ST"}.get(args.segment)
        if loc:
            gr = gr[gr.location == loc]
    m = p.merge(gr, on=["subject_id", "eye", "visit"], how="inner")
    m["pred"] = (m.prob_thinning >= 0.5).astype(int)
    rows = []
    for c in graders:
        g = m.dropna(subset=[c])
        if g.empty:
            continue
        tn, fp, fn, tp = confusion_matrix(g[c].astype(int), g.pred, labels=[0, 1]).ravel()
        rows.append({"reference": c, "n": len(g), "accuracy": (tp + tn) / len(g),
                     "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                     "specificity": tn / (tn + fp) if tn + fp else np.nan,
                     "kappa_model_vs_grader": cohen_kappa_score(g[c].astype(int), g.pred)})
    for a, b in itertools.combinations(graders, 2):
        g = gr.dropna(subset=[a, b])
        if len(g):
            rows.append({"reference": f"{a} vs {b}", "n": len(g),
                         "kappa_model_vs_grader": cohen_kappa_score(g[a].astype(int), g[b].astype(int))})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / f"grader_agreement_{args.segment}_{args.model}.csv", index=False)
    print(res.round(3).to_string(index=False))
    return 0


def cmd_templates(args) -> int:
    idx = pd.read_csv(args.index)
    base = idx[["subject_id", "eye", "visit_matched", "location"]].rename(columns={"visit_matched": "visit"})
    base = base.dropna().drop_duplicates().sort_values(KEY)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = base.copy()
    dev["device_thickness_um"] = ""
    dev.to_csv(args.out_dir / "device_thickness_template.csv", index=False)
    gr = base.copy()
    gr["fellow_1"], gr["fellow_2"], gr["fellow_3"] = "", "", ""
    gr.to_csv(args.out_dir / "grader_labels_template.csv", index=False)
    print(f"Wrote templates to {args.out_dir} ({len(base)} rows)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("device")
    a.add_argument("--features", type=Path, required=True)
    a.add_argument("--device-csv", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, required=True)
    b = sub.add_parser("graders")
    b.add_argument("--predictions", type=Path, required=True)
    b.add_argument("--graders-csv", type=Path, required=True)
    b.add_argument("--segment", default="fovea_both_eyes")
    b.add_argument("--model", default="random_forest")
    b.add_argument("--scheme", default="grouped")
    b.add_argument("--duplication", default="without")
    b.add_argument("--out-dir", type=Path, required=True)
    c = sub.add_parser("templates")
    c.add_argument("--index", type=Path, required=True)
    c.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    return {"device": cmd_device, "graders": cmd_graders, "templates": cmd_templates}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
