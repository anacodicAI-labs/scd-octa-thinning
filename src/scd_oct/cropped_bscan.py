"""Parse cropped OCT B-scan exports (one B-scan per file, no fundus panel).

The Heidelberg "IR&OCT" report has a fundus panel on the left and a B-scan on
the right. The exports handled here are crops of that report: in most files
only the B-scan panel was kept, at a range of display zooms, and in a few the
whole report was kept.

    +-----------------------------------+
    |                                   |
    |        B-scan (speckle)           |
    |                                   |
    | |  <- 200 um vertical scale bar   |
    | 200 um                            |
    +-----------------------------------+

What is read:
  * the B-scan itself, with the scale bar and any report text removed
  * the axial scale (um / px) from the 200 um bar, measured per file, which
    is what makes files at different zooms comparable

What is NOT available, unlike the full report:
  * lateral calibration (um per column). The fundus panel carries the scan
    line and the measurement markers; a crop of the B-scan alone does not say
    how wide the scan is. Features here are therefore axial-only: thickness in
    um, summarised over positions expressed as a fraction of the scan width.

Each file is already one target location, so no region has to be located
within the scan.

Usage:
    python -m scd_oct.cropped_bscan --index <index.csv> --out <features.csv>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import median_filter

from .segment import segment_bscan

SCALE_BAR_UM = 200.0
MIN_BAR_PX = 15              # below this the run is noise, not the bar
# The scan ends carry the optic disc and edge artefacts, where the boundary
# trace can collapse. The published analysis read a small region of interest,
# so the ends did not matter; these features average over the whole scan, so
# the ends are trimmed and any remaining implausible column is dropped.
EDGE_TRIM_FRAC = 0.08
COLUMN_PLAUSIBLE_UM = (60.0, 550.0)
PLAUSIBLE_UM = (80.0, 650.0)
SPECKLE_LEVEL = 20           # a pixel this bright counts as tissue/speckle
SPECKLE_FRAC = 0.15          # a B-scan row has at least this fraction of them
PROFILE_POINTS = 11          # thickness samples across the scan width


@dataclass
class ParsedCrop:
    path: str
    bscan: np.ndarray | None = None
    axial_um_per_px: float = float("nan")
    bar_px: int = 0
    had_fundus_panel: bool = False
    notes: list[str] = field(default_factory=list)


def _longest_run(mask_1d: np.ndarray) -> tuple[int, int]:
    """(start, length) of the longest True run."""
    best_s, best_n, s, n = 0, 0, 0, 0
    for i in range(len(mask_1d)):
        if mask_1d[i]:
            if n == 0:
                s = i
            n += 1
            if n > best_n:
                best_s, best_n = s, n
        else:
            n = 0
    return best_s, best_n


def _fundus_panel_end(rgb: np.ndarray) -> int:
    """Rightmost column of the fundus panel, or 0 when there is no panel.

    The scan box and scan line drawn on the fundus are the only saturated
    green marks in the report, so they identify the panel.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    green = (g > 150) & (r < 130) & (b < 130)
    cols = np.where(green.sum(axis=0) > 5)[0]
    if len(cols) == 0:
        return 0
    return int(cols.max()) + 8


def _find_scale_bar(rgb: np.ndarray, x0: int) -> tuple[int, int, int]:
    """Locate the vertical 200 um bar. Returns (length_px, col, top_row)."""
    h, w, _ = rgb.shape
    white = (rgb[..., 0] > 185) & (rgb[..., 1] > 185) & (rgb[..., 2] > 185)
    y_lo = int(h * 0.45)                               # the bar sits low in the panel
    x_hi = x0 + max(30, int((w - x0) * 0.12))          # and at the panel's left edge
    best_n, best_col, best_top = 0, -1, -1
    for c in range(x0, min(x_hi, w)):
        s, n = _longest_run(white[y_lo:, c])
        if n > best_n:
            best_n, best_col, best_top = n, c, y_lo + s
    return best_n, best_col, best_top


def _bscan_rows(gray: np.ndarray, x0: int) -> tuple[int, int]:
    """First and last row of the B-scan, excluding report text lines.

    Report text is a few bright pixels on black; a B-scan row is speckled
    across its whole width.
    """
    panel = gray[:, x0:]
    frac = (panel > SPECKLE_LEVEL).mean(axis=1)
    rows = np.where(frac > SPECKLE_FRAC)[0]
    if len(rows) == 0:
        return 0, gray.shape[0] - 1
    s, n = _longest_run(frac > SPECKLE_FRAC)
    return s, s + n - 1


def parse_crop(path: Path) -> ParsedCrop:
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    gray = rgb.mean(axis=2)
    out = ParsedCrop(path=str(path))

    x0 = _fundus_panel_end(rgb)
    out.had_fundus_panel = x0 > 0

    bar_px, bar_col, bar_top = _find_scale_bar(rgb, x0)
    out.bar_px = bar_px
    if bar_px < MIN_BAR_PX:
        out.notes.append("axial_scale_bar_not_found")
        return out
    out.axial_um_per_px = SCALE_BAR_UM / bar_px

    r0, r1 = _bscan_rows(gray, x0)
    crop = gray[r0: r1 + 1, x0:].astype(np.float32)

    # blank the scale bar and its label so they are not segmented as retina
    bar_y0 = max(0, bar_top - r0 - 10)
    bar_x1 = min(crop.shape[1], bar_col - x0 + 60)
    crop[bar_y0:, :bar_x1] = 0.0

    out.bscan = crop
    return out


def _window_mean(th: np.ndarray, c0: float, c1: float) -> float:
    a, b = int(np.floor(min(c0, c1))), int(np.ceil(max(c0, c1)))
    a, b = max(a, 0), min(b, len(th) - 1)
    if b <= a:
        return float("nan")
    seg = th[a: b + 1]
    return float(np.nanmean(seg)) if np.isfinite(seg).any() else float("nan")


def extract_one(path: str, eye: str) -> tuple[dict, dict]:
    """Axial-only thickness features for one cropped B-scan."""
    p = parse_crop(Path(path))
    row: dict = {
        "axial_um_per_px": p.axial_um_per_px,
        "scale_bar_px": p.bar_px,
        "had_fundus_panel": p.had_fundus_panel,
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
    th[(th < COLUMN_PLAUSIBLE_UM[0]) | (th > COLUMN_PLAUSIBLE_UM[1])] = np.nan
    th_s = th.copy()
    fin = np.isfinite(th)
    if fin.sum() > 15:
        th_s[fin] = median_filter(th[fin], size=9, mode="nearest")

    # share of the usable (untrimmed) columns that gave a plausible thickness
    row["valid_col_frac"] = float(np.isfinite(th[trim: w - trim]).mean())
    row["thick_mean"] = float(np.nanmean(th_s))
    row["thick_median"] = float(np.nanmedian(th_s))
    row["thick_p10"] = float(np.nanpercentile(th_s, 10))
    row["thick_p25"] = float(np.nanpercentile(th_s, 25))
    row["thick_p75"] = float(np.nanpercentile(th_s, 75))
    row["thick_min"] = float(np.nanmin(th_s)) if fin.any() else float("nan")
    row["thick_max"] = float(np.nanmax(th_s)) if fin.any() else float("nan")
    row["thick_std"] = float(np.nanstd(th_s))

    # halves of the displayed scan. The B-scan is shown as on the fundus, so
    # temporal is the left half for OD and the right half for OS.
    mid = w / 2.0
    left = _window_mean(th_s, trim, mid)
    right = _window_mean(th_s, mid, w - trim)
    temporal, nasal = (left, right) if eye == "OD" else (right, left)
    row["thick_temporal_half"] = temporal
    row["thick_nasal_half"] = nasal
    row["temporal_nasal_ratio"] = temporal / nasal if nasal else float("nan")
    row["thick_centre"] = _window_mean(th_s, 0.4 * w, 0.6 * w)

    # thickness profile at fixed fractions of the scan width, ordered
    # temporal -> nasal so OD and OS scans line up
    edges = np.linspace(trim, w - trim, PROFILE_POINTS + 1)
    prof = []
    for k in range(PROFILE_POINTS):
        prof.append(_window_mean(th_s, edges[k], edges[k + 1]))
    if eye == "OS":
        prof = prof[::-1]
    for k, v in enumerate(prof, start=1):
        row[f"prof{k:02d}"] = v

    v = row["thick_mean"]
    plausible = np.isfinite(v) and PLAUSIBLE_UM[0] <= v <= PLAUSIBLE_UM[1]
    if np.isfinite(v) and not plausible:
        p.notes.append("mean_thickness_implausible")
    row["qc_pass"] = bool(plausible and row["valid_col_frac"] >= 0.7)
    row["qc_notes"] = ";".join(p.notes)
    return row, {"bscan": p.bscan, "b": b, "th": th_s, "roi_cols": []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qc-dir", type=Path, default=None, help="write one overlay PNG per image here")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N rows")
    args = ap.parse_args()

    idx = pd.read_csv(args.index)
    if args.limit:
        idx = idx.head(args.limit)
    rows = []
    for i, r in idx.iterrows():
        try:
            feat, payload = extract_one(r["path"], r["eye"])
        except Exception as exc:                       # keep going; record the failure
            feat, payload = {"qc_pass": False, "qc_notes": f"error:{type(exc).__name__}:{exc}"}, {}
        rows.append({**r.to_dict(), **feat})
        if args.qc_dir is not None and payload:
            from .features import save_qc_png

            name = Path(r["path"]).stem
            title = (
                f"{name}  {r['eye']} {r['location']}  mean={feat.get('thick_mean', float('nan')):.0f} um"
                f"  qc={'PASS' if feat['qc_pass'] else 'FAIL'}  {feat.get('qc_notes', '')}"
            )
            save_qc_png(payload, title, args.qc_dir / f"{name}.png")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(idx)}")

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({len(out)} images, qc_pass={int(out.qc_pass.sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
