"""Locked held-out test and external (cross-cohort) validation.

internal   Patients are split once into development (default 70 %) and a
           held-out test set (30 %), stratified by patient label and saved
           to a JSON file that later runs reuse. On the development set the
           model type and hyper-parameters are chosen by patient-grouped CV;
           the chosen model is refit on all development patients and scored
           ONCE on the test patients.

             all patients
               |-- development 70 %  -> grouped CV: pick model + params, refit
               '-- test 30 %         -> scored once (never seen in training)

           overfitting check: development CV AUC vs test AUC. A large drop
           means the model learned the development patients, not the disease.

external   Train on cohort A (e.g. the original published cohort), test on
           cohort B (e.g. a new cohort) without any refitting.
           Features are physical units (um, mm^2), so they transfer across
           cohorts provided both were extracted with this pipeline.

Usage:
    python -m scd_oct.evaluate internal --features results/features.csv --out-dir results/evaluate
    python -m scd_oct.evaluate external --train-features A/features.csv --test-features B/features.csv \
        --out-dir results/external
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split

from .train import (
    FEATURE_SETS,
    FOVEAL_FEATURES,
    SCAN_ID,
    SEGMENTS,
    ST_FEATURES,
    bootstrap_auc_ci,
    k_scan_table,
    metrics_row,
    model_grid,
    run_cv,
    segment_table,
)

MODELS = ("logistic", "knn", "random_forest")


def load(features: Path, include_qc_fail: bool = False) -> pd.DataFrame:
    df = pd.read_csv(features)
    df = df[df["has_label"]]
    if "vendor_detected" in df.columns:
        # present when the vendor is read from a full report export; cropped
        # B-scan exports carry no vendor banner, so the column is absent
        df = df[df["vendor_detected"] == "heidelberg"]
    if not include_qc_fail:
        df = df[df["qc_pass"]]
    df = df.copy()
    df["y"] = df["y"].astype(int)
    df["segment_id"] = [SCAN_ID[(e, l)] for e, l in zip(df.eye, df.location)]
    return df


def configurations(df: pd.DataFrame):
    """(name, table, feature list) for the configurations we evaluate.

    Only the configurations this cohort's feature table supports: exports
    without lateral calibration have no region or region-of-interest columns.
    """
    available = set(df.columns)
    for fset, feats in FEATURE_SETS.items():
        if not set(feats) <= available:
            continue
        yield f"4_scans/{fset}", k_scan_table(df, 4, feats), feats
    if not set(FOVEAL_FEATURES + ST_FEATURES) <= available:
        return
    for name in ("fovea_both_eyes", "ST_both_eyes", "eye_fovea_plus_ST"):
        t, feats = segment_table(df, SEGMENTS[name])
        yield f"{name}/location_thickness", t, feats


def patient_split(df: pd.DataFrame, test_frac: float, seed: int, path: Path) -> dict:
    if path.is_file():
        split = json.loads(path.read_text())
        print(f"Using locked split {path}")
        return split
    pat = df.groupby("subject_id")["y"].max()          # patient abnormal if any eye abnormal
    dev, test = train_test_split(pat.index.to_numpy(), test_size=test_frac, random_state=seed, stratify=pat.to_numpy())
    split = {"seed": seed, "test_frac": test_frac,
             "dev_subject_ids": sorted(int(x) for x in dev), "test_subject_ids": sorted(int(x) for x in test)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n")
    print(f"Wrote locked split {path}: dev={len(dev)} test={len(test)} patients")
    return split


def select_and_fit(X, y, g, seed: int, n_splits: int):
    """Choose model type by grouped-CV AUC on development data, then refit."""
    best = None
    for model in MODELS:
        res = run_cv(X, y, g, model, "grouped", False, seed, n_splits)
        if res is None:
            continue
        prob, _, _, _ = res
        auc = metrics_row(y, prob)["AUC"]
        if best is None or (np.isfinite(auc) and auc > best[1]):
            best = (model, auc)
    if best is None:
        return None
    model, cv_auc = best
    pipe, grid = model_grid(model, False, seed)
    k = int(min(n_splits, np.bincount(y).min(), len(np.unique(g))))
    gs = GridSearchCV(pipe, grid, cv=StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed),
                      scoring="roc_auc", n_jobs=1)
    gs.fit(X, y, groups=g)
    return model, cv_auc, gs.best_estimator_, gs.best_params_


def evaluate(train_t, test_t, feats, seed, n_splits, label):
    Xtr, ytr, gtr = train_t[feats].to_numpy(float), train_t.y.to_numpy(int), train_t.subject_id.to_numpy()
    Xte, yte, gte = test_t[feats].to_numpy(float), test_t.y.to_numpy(int), test_t.subject_id.to_numpy()
    if len(np.unique(ytr)) < 2 or len(yte) == 0:
        return None, None
    fit = select_and_fit(Xtr, ytr, gtr, seed, n_splits)
    if fit is None:
        return None, None
    model, cv_auc, est, params = fit
    prob = est.predict_proba(Xte)[:, 1]
    m = metrics_row(yte, prob)
    lo, hi = bootstrap_auc_ci(yte, prob, gte, seed=seed)
    row = {"config": label, "model": model, "params": json.dumps(params, default=str),
           "train_rows": len(ytr), "train_patients": int(len(np.unique(gtr))),
           "test_rows": len(yte), "test_patients": int(len(np.unique(gte))),
           "dev_cv_AUC": cv_auc, "test_AUC": m["AUC"], "AUC_drop": cv_auc - m["AUC"],
           "test_AUC_95CI_low": lo, "test_AUC_95CI_high": hi,
           **{f"test_{k}": v for k, v in m.items() if k != "AUC"}}
    pred = test_t[["subject_id", "eye", "visit_matched", "y"]].copy()
    pred["prob_thinning"], pred["config"] = prob, label
    return row, (pred, est, feats)


def _save(rows, preds, models, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / f"{name}_results.csv", index=False)
    if preds:
        pd.concat(preds).to_csv(out_dir / f"{name}_test_predictions.csv", index=False)
    for label, (est, feats) in models.items():
        joblib.dump({"model": est, "features": feats, "config": label},
                    out_dir / f"model_{label.replace('/', '__')}.joblib")
    show = ["config", "model", "train_patients", "test_patients", "dev_cv_AUC", "test_AUC",
            "AUC_drop", "test_AUC_95CI_low", "test_AUC_95CI_high", "test_Accuracy",
            "test_Recall(Sensitivity)", "test_Specificity"]
    print(res[[c for c in show if c in res]].round(3).to_string(index=False))


def cmd_internal(args) -> int:
    df = load(args.features, args.include_qc_fail)
    split = patient_split(df, args.test_frac, args.seed, args.split_json)
    dev_ids, test_ids = set(split["dev_subject_ids"]), set(split["test_subject_ids"])
    rows, preds, models = [], [], {}
    for label, t, feats in configurations(df):
        row, extra = evaluate(t[t.subject_id.isin(dev_ids)], t[t.subject_id.isin(test_ids)],
                              feats, args.seed, args.n_splits, label)
        if row:
            rows.append(row)
            preds.append(extra[0])
            models[label] = (extra[1], extra[2])
    _save(rows, preds, models, args.out_dir, "internal")
    return 0


def cmd_external(args) -> int:
    a, b = load(args.train_features), load(args.test_features)
    tables_b = {label: t for label, t, _ in configurations(b)}
    rows, preds, models = [], [], {}
    for label, ta, feats in configurations(a):
        tb = tables_b.get(label)
        if tb is None:
            continue
        row, extra = evaluate(ta, tb, feats, args.seed, args.n_splits, label)
        if row:
            rows.append(row)
            preds.append(extra[0])
            models[label] = (extra[1], extra[2])
    _save(rows, preds, models, args.out_dir, "external")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("internal")
    i.add_argument("--features", type=Path, required=True)
    i.add_argument("--out-dir", type=Path, required=True)
    i.add_argument("--split-json", type=Path, default=Path("results/splits/patient_split.json"))
    i.add_argument("--test-frac", type=float, default=0.3)
    i.add_argument("--include-qc-fail", action="store_true")
    e = sub.add_parser("external")
    e.add_argument("--train-features", type=Path, required=True)
    e.add_argument("--test-features", type=Path, required=True)
    e.add_argument("--out-dir", type=Path, required=True)
    for p in (i, e):
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()
    return {"internal": cmd_internal, "external": cmd_external}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
