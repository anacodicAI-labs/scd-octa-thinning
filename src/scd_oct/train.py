"""Normal vs thinning classifiers, following Hoyek et al. (RETINA 2026;46:179-186).

Published design
  * scans: 1 = OD fovea, 2 = OD superotemporal (ST), 3 = OS fovea, 4 = OS ST
  * "Segments k" in their Table 2 = using k OCT scans per patient
    (scans 1..k stacked, one row per scan, segment id is an input feature)
  * features per scan: segment id + voxel count / volume of 4 segmented
    regions (3D Slicer)  ->  here: retina pixel count / area of 4 regions
  * Logistic Regression, KNN, Random Forest
  * 80 % train / 20 % test split + cross-validation accuracy
  * "with duplication": the whole data set duplicated before the split

Protocols produced here
  paper_holdout  the published protocol, as written (80/20 split, optional
                 duplication BEFORE the split). With duplication, copies of a
                 test scan are also in the training set, so its scores are
                 optimistic; it is kept only for like-for-like comparison.
  grouped_cv     patient-level StratifiedGroupKFold: all scans of a patient
                 (both eyes, both visits) stay in one fold; optional
                 oversampling inside training folds only; nested grid search;
                 out-of-fold metrics with patient-bootstrap 95% CI.

Feature sets
  paper_regions  segment id + region1..4 pixels + region1..4 area (mm^2)
  thickness      segment id + ROI thickness (CST at the fovea / ST-point
                 thickness), whole-scan mean / p10, temporal:nasal ratio

Extra configurations (grouped_cv only): per location, both eyes pooled, and
eye level (fovea + ST features of the same eye and visit joined).

Usage:
    python -m scd_oct.train --features results/features.csv --out-dir results/models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCAN_ID = {("OD", "foveal"): 1, ("OD", "ST"): 2, ("OS", "foveal"): 3, ("OS", "ST"): 4}

PAPER_REGION_FEATURES = ["segment_id"] + [f"region{k}_pixels" for k in range(1, 5)] + [
    f"region{k}_area_mm2" for k in range(1, 5)]
THICKNESS_FEATURES = ["segment_id", "roi_thick", "thick_mean", "thick_p10", "temporal_nasal_ratio"]
# Axial-only thickness features, for exports that carry a scale bar but no
# lateral calibration (see scd_oct.cropped_bscan). Positions are fractions of
# the scan width, ordered temporal -> nasal.
CROPPED_THICKNESS_FEATURES = [
    "segment_id", "thick_mean", "thick_median", "thick_p10", "thick_p25",
    "thick_p75", "thick_min", "thick_max", "thick_std", "thick_centre",
    "thick_temporal_half", "thick_nasal_half", "temporal_nasal_ratio",
] + [f"prof{k:02d}" for k in range(1, 12)]

FEATURE_SETS = {
    "paper_regions": PAPER_REGION_FEATURES,
    "thickness": THICKNESS_FEATURES,
    "cropped_thickness": CROPPED_THICKNESS_FEATURES,
}

FOVEAL_FEATURES = [
    "roi_thick", "fovea_min", "inner_temporal", "inner_nasal", "outer_temporal",
    "outer_nasal", "outer_tn_ratio", "inner_tn_ratio", "thick_mean", "thick_p10",
    "temporal_nasal_ratio",
]
ST_FEATURES = [
    "roi_thick", "roi_min", "st_wide_1mm", "para_thick", "st_para_ratio",
    "thick_mean", "thick_p10", "temporal_nasal_ratio",
]

# per-location configurations (thickness features specific to the location)
SEGMENTS = {
    "OD_fovea": dict(eye=["OD"], location="foveal"),
    "OD_ST": dict(eye=["OD"], location="ST"),
    "OS_fovea": dict(eye=["OS"], location="foveal"),
    "OS_ST": dict(eye=["OS"], location="ST"),
    "fovea_both_eyes": dict(eye=["OD", "OS"], location="foveal"),
    "ST_both_eyes": dict(eye=["OD", "OS"], location="ST"),
    "eye_fovea_plus_ST": dict(eye=["OD", "OS"], location="both"),
}


def k_scan_table(df: pd.DataFrame, k: int, feats: list[str]) -> pd.DataFrame:
    """Rows = scans with segment id <= k (the paper's 'k OCT scans per patient')."""
    d = df[df.segment_id <= k]
    return d[["subject_id", "eye", "location", "visit_matched", "y", *feats]].reset_index(drop=True)


class Oversampled(BaseEstimator, ClassifierMixin):
    """Duplicate minority-class rows (with replacement) before fitting.

    Used inside a CV fold, so test rows are never duplicated.
    """

    def __init__(self, estimator=None, random_state: int = 0):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            extra = counts.max() - n
            if extra > 0:
                idx.append(rng.choice(np.where(y == c)[0], size=extra, replace=True))
        idx = np.concatenate(idx)
        self.estimator_ = clone(self.estimator).fit(X[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def model_grid(name: str, oversample: bool, seed: int):
    if name == "logistic":
        base = LogisticRegression(max_iter=5000, random_state=seed)
        grid = {"C": [0.01, 0.1, 1.0, 10.0]}
    elif name == "knn":
        base = KNeighborsClassifier()
        grid = {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]}
    elif name == "random_forest":
        base = RandomForestClassifier(random_state=seed, n_jobs=1)
        grid = {"n_estimators": [100], "max_depth": [None, 3, 5], "min_samples_leaf": [1, 3]}
    else:
        raise ValueError(name)
    if oversample:
        clf = Oversampled(base, random_state=seed)
        grid = {f"clf__estimator__{k}": v for k, v in grid.items()}
    else:
        clf = base
        grid = {f"clf__{k}": v for k, v in grid.items()}
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)])
    return pipe, grid


def segment_table(df: pd.DataFrame, seg: dict) -> tuple[pd.DataFrame, list[str]]:
    d = df[df.eye.isin(seg["eye"])]
    if seg["location"] in ("foveal", "ST"):
        feats = FOVEAL_FEATURES if seg["location"] == "foveal" else ST_FEATURES
        d = d[d.location == seg["location"]]
        return d[["subject_id", "eye", "visit_matched", "y", *feats]].reset_index(drop=True), feats
    # eye level: join foveal + ST rows of the same eye and visit
    key = ["subject_id", "eye", "visit_matched"]
    fv = d[d.location == "foveal"][key + ["y", *FOVEAL_FEATURES]].add_prefix("fov_")
    st = d[d.location == "ST"][key + ST_FEATURES].add_prefix("st_")
    fv = fv.rename(columns={f"fov_{k}": k for k in key + ["y"]})
    st = st.rename(columns={f"st_{k}": k for k in key})
    m = fv.merge(st, on=key, how="inner")
    feats = [c for c in m.columns if c.startswith(("fov_", "st_"))]
    return m.reset_index(drop=True), feats


def metrics_row(y, prob, thr=0.5) -> dict:
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred),
        "Recall(Sensitivity)": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1-score": f1_score(y, pred, zero_division=0),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "AUC": roc_auc_score(y, prob) if len(np.unique(y)) > 1 else float("nan"),
    }


def bootstrap_auc_ci(y, prob, groups, n=1000, seed=0) -> tuple[float, float]:
    """95% CI of AUC, resampling patients (not images)."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        idx = np.concatenate([by_g[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], prob[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_cv(X, y, groups, model: str, scheme: str, oversample: bool, seed: int, n_splits: int):
    """Out-of-fold probabilities with nested grid search."""
    k = int(min(n_splits, np.bincount(y).min()))
    if k < 2:
        return None
    if scheme == "paper":
        outer = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(outer.split(X, y))
    else:
        k = int(min(k, len(np.unique(groups))))
        outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(outer.split(X, y, groups))
    prob = np.full(len(y), np.nan)
    inner_scores, best_params = [], []
    for tr, te in splits:
        pipe, grid = model_grid(model, oversample, seed)
        k_in = int(min(3, np.bincount(y[tr]).min()))
        if k_in < 2:
            fitted = pipe.fit(X[tr], y[tr])
            inner_scores.append(float("nan"))
            best_params.append({})
        else:
            if scheme == "paper":
                inner = StratifiedKFold(n_splits=k_in, shuffle=True, random_state=seed)
                gs = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=1)
                gs.fit(X[tr], y[tr])
            else:
                inner = StratifiedGroupKFold(n_splits=k_in, shuffle=True, random_state=seed)
                gs = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=1)
                gs.fit(X[tr], y[tr], groups=groups[tr])
            fitted = gs.best_estimator_
            inner_scores.append(float(gs.best_score_))
            best_params.append({kk: (vv if not isinstance(vv, np.generic) else vv.item()) for kk, vv in gs.best_params_.items()})
        prob[te] = fitted.predict_proba(X[te])[:, 1]
    return prob, float(np.nanmean(inner_scores)), best_params, k


def run_paper_holdout(X, y, model: str, duplicate: bool, seed: int):
    """Published protocol: (optional) duplicate all rows, 80/20 split,
    grid search on train, metrics on the 20 % test, 5-fold CV accuracy on train."""
    from sklearn.model_selection import cross_val_score, train_test_split

    if duplicate:
        X, y = np.concatenate([X, X]), np.concatenate([y, y])
    strat = y if np.bincount(y).min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=strat)
    pipe, grid = model_grid(model, False, seed)
    k = int(min(5, np.bincount(ytr).min()))
    if k < 2:
        return None
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=1).fit(Xtr, ytr)
    cv_acc = float(cross_val_score(gs.best_estimator_, Xtr, ytr, cv=cv, scoring="accuracy").mean())
    prob = gs.best_estimator_.predict_proba(Xte)[:, 1]
    return yte, prob, cv_acc, gs.best_params_


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--include-qc-fail", action="store_true", help="also use images that failed QC")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df["has_label"] & (df["vendor_detected"] == "heidelberg")]
    if not args.include_qc_fail:
        df = df[df["qc_pass"]]
    df["y"] = df["y"].astype(int)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df["segment_id"] = [SCAN_ID[(e, l)] for e, l in zip(df.eye, df.location)]
    rows, preds, single = [], [], []
    models = ("logistic", "knn", "random_forest")

    def record(protocol, dup, model, config, fset, y_eval, prob, cv_acc, groups, params, n_rows, n_pat, k):
        m = metrics_row(y_eval, prob)
        lo, hi = bootstrap_auc_ci(y_eval, prob, groups, seed=args.seed) if groups is not None else (np.nan, np.nan)
        rows.append({"protocol": protocol, "duplication": dup, "model": model, "config": config,
                     "feature_set": fset, "n_rows": n_rows, "n_patients": n_pat,
                     "n_abnormal": int(np.sum(y_eval)) if protocol == "grouped_cv" else np.nan,
                     "n_eval": len(y_eval), "folds": k, **m, "Cross-validation accuracy": cv_acc,
                     "AUC_95CI_low": lo, "AUC_95CI_high": hi, "best_params": json.dumps(params, default=str)})

    # ---------- the paper's configurations: k scans per patient ----------
    for fset, feats in FEATURE_SETS.items():
        for k_scans in (1, 2, 3, 4):
            t = k_scan_table(df, k_scans, feats)
            if len(t) < 10 or t.y.nunique() < 2:
                continue
            X, y, g = t[feats].to_numpy(float), t.y.to_numpy(int), t.subject_id.to_numpy()
            X = SimpleImputer(strategy="median").fit_transform(X)
            cfg = f"{k_scans}_scan" + ("s" if k_scans > 1 else "")
            for model in models:
                for dup in (False, True):
                    r = run_paper_holdout(X, y, model, dup, args.seed)
                    if r is not None:
                        yte, prob, cv_acc, params = r
                        record("paper_holdout", "with" if dup else "without", model, cfg, fset,
                               yte, prob, cv_acc, None, params, len(y), len(np.unique(g)), 5)
                    res_cv = run_cv(X, y, g, model, "grouped", dup, args.seed, args.n_splits)
                    if res_cv is not None:
                        prob, cv_acc, params, kf = res_cv
                        record("grouped_cv", "with" if dup else "without", model, cfg, fset,
                               y, prob, cv_acc, g, params, len(y), len(np.unique(g)), kf)
                        p = t[["subject_id", "eye", "location", "visit_matched", "y"]].copy()
                        p["prob_thinning"] = prob
                        p["protocol"], p["duplication"], p["model"], p["config"], p["feature_set"] = (
                            "grouped_cv", "with" if dup else "without", model, cfg, fset)
                        preds.append(p)
            print(f"done {fset} {cfg}: rows={len(y)} patients={len(np.unique(g))} abnormal={int(y.sum())}")

    # ---------- per-location thickness models (grouped CV) ----------
    for seg_name, seg in SEGMENTS.items():
        t, feats = segment_table(df, seg)
        if len(t) < 10 or t.y.nunique() < 2:
            print(f"skip {seg_name}: n={len(t)}")
            continue
        X, y, g = t[feats].to_numpy(float), t.y.to_numpy(int), t.subject_id.to_numpy()

        roi = "roi_thick" if "roi_thick" in t else "st_roi_thick"
        r = t[roi].to_numpy(float)
        ok = np.isfinite(r)
        if ok.sum() > 5 and len(np.unique(y[ok])) > 1:
            lo, hi = bootstrap_auc_ci(y[ok], -r[ok], g[ok], seed=args.seed)
            single.append({"config": seg_name, "feature": roi, "n": int(ok.sum()),
                           "AUC": roc_auc_score(y[ok], -r[ok]), "AUC_95CI_low": lo, "AUC_95CI_high": hi,
                           "mean_um_normal": float(np.nanmean(r[y == 0])),
                           "mean_um_abnormal": float(np.nanmean(r[y == 1]))})
        for model in models:
            for dup in (False, True):
                res_cv = run_cv(X, y, g, model, "grouped", dup, args.seed, args.n_splits)
                if res_cv is None:
                    continue
                prob, cv_acc, params, kf = res_cv
                record("grouped_cv", "with" if dup else "without", model, seg_name, "location_thickness",
                       y, prob, cv_acc, g, params, len(y), len(np.unique(g)), kf)
                p = t[["subject_id", "eye", "visit_matched", "y"]].copy()
                p["location"] = seg["location"]
                p["prob_thinning"] = prob
                p["protocol"], p["duplication"], p["model"], p["config"], p["feature_set"] = (
                    "grouped_cv", "with" if dup else "without", model, seg_name, "location_thickness")
                preds.append(p)
        print(f"done {seg_name}: n={len(y)} patients={len(np.unique(g))} abnormal={int(y.sum())}")

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "cv_metrics.csv", index=False)
    pd.concat(preds).to_csv(args.out_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(single).to_csv(args.out_dir / "thickness_only_auc.csv", index=False)

    # same layout as Table 2 of the paper, one sheet per protocol x feature set
    cols = ["config", "Accuracy", "Cross-validation accuracy", "Recall(Sensitivity)", "Specificity",
            "Precision", "F1-score", "TP", "TN", "FP", "FN", "AUC", "AUC_95CI_low", "AUC_95CI_high",
            "n_rows", "n_patients", "n_eval"]
    with pd.ExcelWriter(args.out_dir / "results_like_paper.xlsx") as xw:
        for (protocol, fset), sub in res.groupby(["protocol", "feature_set"]):
            sheet = f"{protocol}_{fset}"[:31]
            r0 = 0
            for dup in ("without", "with"):
                pd.DataFrame([[f"{dup.upper()} DUPLICATION OF VALUES"]]).to_excel(
                    xw, sheet_name=sheet, startrow=r0, index=False, header=False)
                r0 += 1
                for model in models:
                    s_ = sub[(sub.duplication == dup) & (sub.model == model)][cols].round(3)
                    pd.DataFrame([[model]]).to_excel(xw, sheet_name=sheet, startrow=r0, index=False, header=False)
                    s_.to_excel(xw, sheet_name=sheet, startrow=r0 + 1, index=False)
                    r0 += len(s_) + 3
        pd.DataFrame(single).round(3).to_excel(xw, sheet_name="thickness_only_auc", index=False)
    print(f"Wrote {args.out_dir}/cv_metrics.csv, results_like_paper.xlsx, oof_predictions.csv, thickness_only_auc.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
