"""Thickness change between the initial and final visit of each eye.

For every patient x eye x location with both visits:
    delta_um  = roi_thick(final) - roi_thick(initial)
    delta_pct = 100 * delta_um / roi_thick(initial)

Summarised by the eye's final-visit label.

Usage:
    python -m scd_oct.longitudinal --features results/features.csv --out-dir results/longitudinal
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[(df.vendor_detected == "heidelberg") & df.qc_pass]
    key = ["subject_id", "eye", "location"]
    ini = df[df.visit_matched == "initial"].set_index(key)
    fin = df[df.visit_matched == "final"].set_index(key)
    both = ini[["roi_thick", "y"]].join(fin[["roi_thick", "y"]], lsuffix="_initial", rsuffix="_final", how="inner")
    both["delta_um"] = both.roi_thick_final - both.roi_thick_initial
    both["delta_pct"] = 100 * both.delta_um / both.roi_thick_initial
    both = both.reset_index()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    both.to_csv(args.out_dir / "thickness_change.csv", index=False)
    summ = (both.groupby(["location", "y_final"])[["delta_um", "delta_pct"]]
            .agg(["count", "mean", "std", "median"]).round(2))
    summ.to_csv(args.out_dir / "thickness_change_summary.csv")
    print(summ.to_string())
    print(f"Wrote {args.out_dir}/thickness_change.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
