"""A/B test of evaluation protocols: the published protocol vs patient-level splits.

Only the way the data is split changes between arms. Features, models,
hyper-parameter grids and random seeds are identical, and every arm is run on
the same seeds, so arms can be compared seed by seed (paired).

Arms
  A_dup_then_split   published protocol: duplicate every scan, then random
                     80/20 split of scans
  A0_scan_split      random 80/20 split of scans, no duplication
                     (isolates the second leak: same patient on both sides)
  B_patient_split    80/20 split of PATIENTS (every scan of a patient on one side)
  B_patient_split_os B plus minority oversampling inside the training set only
                     (the duplication step done after the split)

    A_dup_then_split    copy -> split scans     test scans have copies in train
    A0_scan_split       split scans             test patients also in train
    B_patient_split     split patients          no overlap
    B_patient_split_os  split patients -> copy  no overlap

Checks per arm
  leak audit        share of test scans with an identical feature vector in
                    train, and share of test patients also present in train
  permutation null  labels shuffled at patient level before the split. A
                    protocol that measures disease signal must give AUC ~0.5
                    here; a leaky protocol can still score high.
  paired difference AUC(arm) - AUC(B_patient_split) per seed, with a 95 %
                    percentile interval and a Wilcoxon signed-rank p-value

Usage:
    python -m scd_oct.ab_test --features results/features.csv --out-dir results/ab_test --repeats 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split

from .evaluate import load
from .train import (
    FEATURE_SETS,
    SEGMENTS,
    ST_FEATURES,
    k_scan_table,
    metrics_row,
    model_grid,
    segment_table,
)

ARMS = ("A_dup_then_split", "A0_scan_split", "B_patient_split", "B_patient_split_os")
REFERENCE_ARM = "B_patient_split"


def split_indices(arm: str, y: np.ndarray, g: np.ndarray, seed: int):
    """Return (train_idx, test_idx) into the arm's row array, and that array's
    index back into the original rows (duplicated rows map to the same original)."""
    n = len(y)
    if arm == "A_dup_then_split":
        src = np.concatenate([np.arange(n), np.arange(n)])
        tr, te = train_test_split(np.arange(2 * n), test_size=0.2, random_state=seed, stratify=y[src])
        return src, tr, te
    src = np.arange(n)
    if arm == "A0_scan_split":
        tr, te = train_test_split(src, test_size=0.2, random_state=seed, stratify=y)
        return src, tr, te
    # patient-level 80/20: first fold of a 5-fold stratified group split
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(np.zeros(n), y, g))
    return src, tr, te


def fit_predict(arm, model, Xtr, ytr, gtr, Xte, seed):
    oversample = arm == "B_patient_split_os"
    pipe, grid = model_grid(model, oversample, seed)
    k = int(min(3, np.bincount(ytr).min()))
    if arm.startswith("B"):
        k = int(min(k, len(np.unique(gtr))))
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=1).fit(Xtr, ytr, groups=gtr)
    else:  # the published protocol tunes on random (scan-level) folds
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=1).fit(Xtr, ytr)
    return gs.best_estimator_.predict_proba(Xte)[:, 1]


def permute_by_patient(y, g, rng):
    """Shuffle labels between patients; each patient keeps one consistent label set."""
    pats = np.unique(g)
    pat_y = {p: y[g == p] for p in pats}
    donors = rng.permutation(pats)
    out = y.copy()
    for p, d in zip(pats, donors):
        idx = np.where(g == p)[0]
        out[idx] = rng.choice(pat_y[d], size=len(idx), replace=True)
    return out


def one_run(arm, model, X, y, g, seed):
    src, tr, te = split_indices(arm, y, g, seed)
    Xa, ya, ga = X[src], y[src], g[src]
    if len(np.unique(ya[tr])) < 2 or len(np.unique(ya[te])) < 2:
        return None
    prob = fit_predict(arm, model, Xa[tr], ya[tr], ga[tr], Xa[te], seed)
    m = metrics_row(ya[te], prob)
    # leak audit
    train_rows = {tuple(np.round(r, 6)) for r in Xa[tr]}
    dup_share = float(np.mean([tuple(np.round(r, 6)) in train_rows for r in Xa[te]]))
    te_pat = set(ga[te])
    pat_share = len(te_pat & set(ga[tr])) / len(te_pat)
    return {**m, "test_scans_with_copy_in_train": dup_share,
            "test_patients_also_in_train": pat_share,
            "n_train": len(tr), "n_test": len(te), "test_patients": len(te_pat)}


def configurations(df):
    """Configurations this cohort's feature table can support.

    A cohort whose exports lack lateral calibration has no region or
    region-of-interest features, so those configurations are skipped rather
    than run on missing columns.
    """
    available = set(df.columns)
    for fset in ("paper_regions", "thickness", "cropped_thickness"):
        feats = FEATURE_SETS[fset]
        if not set(feats) <= available:
            continue
        yield f"4_scans/{fset}", k_scan_table(df, 4, feats), feats
    if set(ST_FEATURES) <= available:
        t, feats = segment_table(df, SEGMENTS["ST_both_eyes"])
        yield "ST_both_eyes/location_thickness", t, feats


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cfg, model, arm, null), s in runs.groupby(["config", "model", "arm", "labels"]):
        row = {"config": cfg, "model": model, "arm": arm, "labels": null, "repeats": len(s)}
        for col in ("AUC", "Accuracy", "Recall(Sensitivity)", "Specificity",
                    "test_scans_with_copy_in_train", "test_patients_also_in_train"):
            v = s[col].dropna()
            row[f"{col}_mean"] = v.mean()
            row[f"{col}_p2.5"] = v.quantile(0.025)
            row[f"{col}_p97.5"] = v.quantile(0.975)
        out.append(row)
    return pd.DataFrame(out)


def paired(runs: pd.DataFrame) -> pd.DataFrame:
    real = runs[runs.labels == "real"]
    out = []
    for (cfg, model), s in real.groupby(["config", "model"]):
        ref = s[s.arm == REFERENCE_ARM].set_index("seed")["AUC"]
        for arm in ARMS:
            if arm == REFERENCE_ARM:
                continue
            a = s[s.arm == arm].set_index("seed")["AUC"]
            common = a.index.intersection(ref.index)
            d = (a[common] - ref[common]).dropna()
            if len(d) < 5:
                continue
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            out.append({"config": cfg, "model": model, "arm": arm, "vs": REFERENCE_ARM,
                        "pairs": len(d), "AUC_diff_mean": d.mean(),
                        "AUC_diff_p2.5": d.quantile(0.025), "AUC_diff_p97.5": d.quantile(0.975),
                        "arm_wins_share": float((d > 0).mean()), "wilcoxon_p": p})
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--null-repeats", type=int, default=20)
    ap.add_argument("--models", nargs="+", default=["random_forest", "logistic"])
    ap.add_argument("--resume", action="store_true",
                    help="keep configurations already complete in ab_runs.csv")
    args = ap.parse_args()

    df = load(args.features)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, done = [], set()
    runs_csv = args.out_dir / "ab_runs.csv"
    if args.resume and runs_csv.is_file():
        prev = pd.read_csv(runs_csv)
        rows = prev.to_dict("records")
        done = set(prev.config)
        print(f"resuming: {sorted(done)} already done")
    for cfg, t, feats in configurations(df):
        if cfg in done:
            continue
        X, y, g = t[feats].to_numpy(float), t.y.to_numpy(int), t.subject_id.to_numpy()
        for model in args.models:
            for arm in ARMS:
                for seed in range(args.repeats):
                    r = one_run(arm, model, X, y, g, seed)
                    if r:
                        rows.append({"config": cfg, "model": model, "arm": arm, "labels": "real", "seed": seed, **r})
                for seed in range(args.null_repeats):
                    yp = permute_by_patient(y, g, np.random.RandomState(1000 + seed))
                    r = one_run(arm, model, X, yp, g, seed)
                    if r:
                        rows.append({"config": cfg, "model": model, "arm": arm, "labels": "shuffled", "seed": seed, **r})
                print(f"done {cfg} {model} {arm}", flush=True)
        pd.DataFrame(rows).to_csv(args.out_dir / "ab_runs.csv", index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out_dir / "ab_runs.csv", index=False)
    summ = summarise(runs)
    summ.to_csv(args.out_dir / "ab_summary.csv", index=False)
    pr = paired(runs)
    pr.to_csv(args.out_dir / "ab_paired.csv", index=False)

    show = summ[["config", "model", "arm", "labels", "AUC_mean", "AUC_p2.5", "AUC_p97.5",
                 "test_scans_with_copy_in_train_mean", "test_patients_also_in_train_mean"]]
    print(show.round(3).to_string(index=False))
    print(pr.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
