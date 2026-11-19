"""Retinal thickness features for every indexed image + QC overlays.

Per image:
  1. parse the screenshot (calibrated B-scan, scan line, yellow ST marker)
  2. segment ILM and BM -> thickness profile (um) along the scan
  3. locate the region of interest
       foveal scan : foveal pit = thinnest point in the central part of the scan
       ST scan     : ST point from the yellow marker (3 mm temporal, 1 mm superior)
  4. summarise thickness around it (ETDRS-style rings for the foveal scan)

Orientation: the B-scan is displayed as on the fundus image, so
  OD -> temporal is LEFT  (smaller column)
  OS -> temporal is RIGHT (larger column)

Usage:
    python -m scd_oct.features --index results/index.csv --out results/features.csv --qc-dir results/qc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .screenshot import ST_TEMPORAL_UM, parse_screenshot
from .segment import segment_bscan

EDGE_TRIM_FRAC = 0.03         # ignore scan ends (optic disc, edge artefacts)
PLAUSIBLE_UM = (80.0, 650.0)  # outside this range a measurement is flagged


def temporal_sign(eye: str) -> int:
    return -1 if eye == "OD" else 1


def _window_mean(th: np.ndarray, c0: float, c1: float) -> float:
    a, b = int(np.floor(min(c0, c1))), int(np.ceil(max(c0, c1)))
    a, b = max(a, 0), min(b, len(th) - 1)
    if b <= a:
        return float("nan")
    seg = th[a: b + 1]
    return float(np.nanmean(seg)) if np.isfinite(seg).any() else float("nan")


def _ring(th, center, um_per_col, r0_um, r1_um, side):
    """Mean thickness between r0..r1 um from center on one side (+1 / -1)."""
    c0 = center + side * r0_um / um_per_col
    c1 = center + side * r1_um / um_per_col
    return _window_mean(th, c0, c1)


def extract_one(path: str, eye: str, location: str) -> tuple[dict, dict]:
    """Return (feature row, plotting payload)."""
    p = parse_screenshot(Path(path), eye)
    row: dict = {
        "vendor_detected": p.vendor,
        "calibration": p.calibration,
        "qc_notes": ";".join(p.notes),
    }
    if p.bscan is None:
        row["qc_pass"] = False
        return row, {}

    b = segment_bscan(p.bscan, p.axial_um_per_px)
    th = b.thickness_px() * p.axial_um_per_px
    w = len(th)
    trim = int(EDGE_TRIM_FRAC * w)
    th[:trim] = np.nan
    th[w - trim:] = np.nan
    th_s = th.copy()
    fin = np.isfinite(th)
    if fin.sum() > 15:
        th_s[fin] = median_filter(th[fin], size=9, mode="nearest")

    um_col = p.lateral_um_per_bscan_px
    ts = temporal_sign(eye)
    row.update(
        {
            "axial_um_per_px": p.axial_um_per_px,
            "lateral_um_per_col": um_col,
            "scan_length_um": um_col * w,
            "valid_col_frac": float(np.isfinite(th).mean()),
            "has_yellow_marker": p.has_yellow_marker,
            "thick_mean": float(np.nanmean(th_s)),
            "thick_median": float(np.nanmedian(th_s)),
            "thick_p10": float(np.nanpercentile(th_s, 10)),
            "thick_std": float(np.nanstd(th_s)),
        }
    )
    # temporal vs nasal half of the whole scan (SCR thinning is temporal)
    mid = w / 2.0
    left = _window_mean(th_s, trim, mid)
    right = _window_mean(th_s, mid, w - trim)
    temporal, nasal = (left, right) if ts < 0 else (right, left)
    row["thick_temporal_half"] = temporal
    row["thick_nasal_half"] = nasal
    row["temporal_nasal_ratio"] = temporal / nasal if nasal else float("nan")

    # Paper-style region features: the published model used, per scan, four
    # segmented regions with their voxel count and volume (3D Slicer). The 2-D
    # analogue on one B-scan: split the usable scan into 4 equal regions
    # (ordered temporal -> nasal) and measure the retina cross-section in each
    # as a pixel count and an area in mm^2.
    cols = np.arange(trim, w - trim)
    edges = np.linspace(cols[0], cols[-1] + 1, 5).astype(int)
    order = range(4) if ts < 0 else range(3, -1, -1)       # temporal first
    px_th = b.thickness_px()
    for k, q in enumerate(order, start=1):
        seg = px_th[edges[q]: edges[q + 1]]
        seg = seg[np.isfinite(seg)]
        row[f"region{k}_pixels"] = float(seg.sum())
        row[f"region{k}_area_mm2"] = float(seg.sum() * p.axial_um_per_px * um_col / 1e6)

    roi_cols: list[float] = []
    notes = list(p.notes)

    if location == "foveal":
        lo, hi = int(0.3 * w), int(0.7 * w)
        centre = th_s[lo:hi]
        if np.isfinite(centre).any():
            pit = lo + int(np.nanargmin(centre))
        else:
            pit = w // 2
            notes.append("pit_not_found")
        row["roi_col"] = pit
        row["roi_thick"] = _window_mean(th_s, pit - 500 / um_col, pit + 500 / um_col)   # central 1 mm (CST)
        row["fovea_min"] = float(np.nanmin(th_s[max(0, pit - 3): pit + 4])) if np.isfinite(th_s[max(0, pit - 3): pit + 4]).any() else float("nan")
        row["inner_temporal"] = _ring(th_s, pit, um_col, 500, 1500, ts)
        row["inner_nasal"] = _ring(th_s, pit, um_col, 500, 1500, -ts)
        row["outer_temporal"] = _ring(th_s, pit, um_col, 1500, 3000, ts)
        row["outer_nasal"] = _ring(th_s, pit, um_col, 1500, 3000, -ts)
        row["outer_tn_ratio"] = row["outer_temporal"] / row["outer_nasal"] if row["outer_nasal"] else float("nan")
        row["inner_tn_ratio"] = row["inner_temporal"] / row["inner_nasal"] if row["inner_nasal"] else float("nan")
        row["st_outside_um"] = 0.0
        roi_cols = [pit - 500 / um_col, pit + 500 / um_col]
    else:
        if p.has_yellow_marker:
            st_col = p.fundus_x_to_bscan_col(p.st_fundus_x)
            fov_col = p.fundus_x_to_bscan_col(p.fovea_fundus_x)
        else:
            fov_col = (w - 1) / 2.0
            st_col = fov_col + ts * ST_TEMPORAL_UM / um_col
            notes.append("st_point_from_scan_centre")
        outside = 0.0
        if st_col < trim:
            outside = (trim - st_col) * um_col
            st_col = float(trim)
        elif st_col > w - 1 - trim:
            outside = (st_col - (w - 1 - trim)) * um_col
            st_col = float(w - 1 - trim)
        if outside > 0:
            notes.append(f"st_point_outside_scan_by_{outside:.0f}um")
        half = 250 / um_col                                                   # 0.5 mm window
        row["roi_col"] = st_col
        row["roi_thick"] = _window_mean(th_s, st_col - half, st_col + half)
        row["roi_min"] = float(np.nanmin(th_s[int(max(0, st_col - half)): int(st_col + half) + 1])) if np.isfinite(th_s[int(max(0, st_col - half)): int(st_col + half) + 1]).any() else float("nan")
        row["st_wide_1mm"] = _window_mean(th_s, st_col - 2 * half, st_col + 2 * half)
        # ST point relative to the parafoveal part of the same scan line
        row["para_thick"] = _window_mean(th_s, fov_col - 2 * half, fov_col + 2 * half)
        row["st_para_ratio"] = row["roi_thick"] / row["para_thick"] if row["para_thick"] else float("nan")
        row["st_outside_um"] = outside
        roi_cols = [st_col - half, st_col + half]

    v = row.get("roi_thick", float("nan"))
    qc = (
        p.calibration == "measured"
        and row["valid_col_frac"] >= 0.7
        and np.isfinite(v)
        and PLAUSIBLE_UM[0] <= v <= PLAUSIBLE_UM[1]
        and row["st_outside_um"] <= 500.0
    )
    if np.isfinite(v) and not (PLAUSIBLE_UM[0] <= v <= PLAUSIBLE_UM[1]):
        notes.append("roi_thickness_implausible")
    row["qc_pass"] = bool(qc)
    row["qc_notes"] = ";".join(notes)
    return row, {"bscan": p.bscan, "b": b, "roi_cols": roi_cols, "th": th_s}


def save_qc_png(payload: dict, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, b = payload["bscan"], payload["b"]
    x = np.arange(img.shape[1])
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.imshow(img, cmap="gray", aspect="auto")
    ax.plot(x, b.ilm, color="red", lw=0.8, label="ILM")
    ax.plot(x, b.bm, color="yellow", lw=0.8, label="BM")
    for c in payload["roi_cols"]:
        ax.axvline(c, color="magenta", lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    ax2.plot(x, payload["th"], color="black", lw=0.8)
    for c in payload["roi_cols"]:
        ax2.axvline(c, color="magenta", lw=0.8)
    ax2.set_ylabel("um")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=70)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qc-dir", type=Path, default=None, help="write one overlay PNG per image here")
    args = ap.parse_args()

    idx = pd.read_csv(args.index)
    rows = []
    for i, r in idx.iterrows():
        try:
            feat, payload = extract_one(r["path"], r["eye"], r["location"])
        except Exception as exc:  # keep going; the failure is recorded
            feat, payload = {"qc_pass": False, "qc_notes": f"error:{type(exc).__name__}:{exc}"}, {}
        rows.append({**r.to_dict(), **feat})
        if args.qc_dir is not None and payload:
            name = Path(r["path"]).stem
            title = f"{name}  ROI={feat.get('roi_thick', float('nan')):.0f} um  qc={'PASS' if feat['qc_pass'] else 'FAIL'}  {feat.get('qc_notes', '')}"
            save_qc_png(payload, title, args.qc_dir / f"{name}.png")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(idx)}")

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({len(out)} images, qc_pass={int(out.qc_pass.sum())})")
    print(out.groupby(["vendor_detected", "qc_pass"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
