"""ILM and Bruch's membrane (BM) boundaries on a single OCT B-scan.

Total retinal thickness = BM - ILM, the same definition the Heidelberg
software reports (and that eyepy's ILM / BM layers give from E2E files).

Method (classical, no training data needed):

  column intensity profile (top -> bottom)

    vitreous   dark speckle
    ---------  ILM: first sustained rise above the tissue threshold
    retina     layered bands
    ---------  RPE: brightest continuous outer band
    ---------  BM : strongest bright->dark drop just below the RPE
    choroid

  Each boundary is traced as a smooth path across columns with dynamic
  programming (the boundary may move at most `max_jump` px per column).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


@dataclass
class Boundaries:
    ilm: np.ndarray          # row per column (float, NaN = invalid)
    rpe: np.ndarray
    bm: np.ndarray
    valid: np.ndarray        # bool per column

    def thickness_px(self) -> np.ndarray:
        t = self.bm - self.ilm
        t[~self.valid] = np.nan
        return t


def _dp_path(score: np.ndarray, allowed: np.ndarray, max_jump: int, penalty: float = 1000.0) -> np.ndarray:
    """Max-score path, one row per column, |dy| <= max_jump between columns.

    Pixels outside `allowed` are penalised (not forbidden), so a path always
    exists even when the allowed band jumps between columns.
    """
    h, w = score.shape
    neg = -1e12
    s = np.where(allowed, score, score - penalty).astype(np.float64)
    acc = np.full((h, w), neg, dtype=np.float64)
    back = np.zeros((h, w), dtype=np.int32)
    acc[:, 0] = s[:, 0]
    rows = np.arange(h)
    for x in range(1, w):
        prev = acc[:, x - 1]
        best_val = np.full(h, neg)
        best_idx = rows.copy()
        for d in range(-max_jump, max_jump + 1):
            src = rows + d
            ok = (src >= 0) & (src < h)
            cand = np.full(h, neg)
            cand[ok] = prev[src[ok]]
            better = cand > best_val
            best_val[better] = cand[better]
            best_idx[better] = src[better]
        acc[:, x] = best_val + s[:, x]
        back[:, x] = best_idx
    path = np.zeros(w, dtype=np.int32)
    path[-1] = int(np.argmax(acc[:, -1]))
    for x in range(w - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path


def segment_bscan(
    img: np.ndarray,
    axial_um_per_px: float,
    *,
    max_jump: int = 3,
) -> Boundaries:
    h, w = img.shape
    outside = gaussian_filter(img, sigma=2) < 3.0          # black area outside the scan
    col_valid = (~outside).sum(axis=0) > 0.3 * h

    smooth_strong = gaussian_filter(img, sigma=(3, 3))
    smooth = gaussian_filter(img, sigma=(1.5, 3))
    smooth_band = gaussian_filter(img, sigma=(2, 6))
    yy = np.arange(h)[:, None]
    um = 1.0 / axial_um_per_px                              # px per um

    if col_valid.sum() < 20:
        nan = np.full(w, np.nan)
        return Boundaries(nan, nan.copy(), nan.copy(), np.zeros(w, bool))

    # ---- RPE: the LOWEST bright band (the RNFL can be as bright) ----
    # per column: deepest row still >= 70% of that column's peak brightness
    deep = np.full(w, np.nan)
    for x in range(w):
        if not col_valid[x]:
            continue
        col = np.where(outside[:, x], 0.0, smooth_band[:, x])
        ys = np.where(col >= 0.7 * col.max())[0]
        if len(ys):
            deep[x] = ys.max()
    okd = np.isfinite(deep)
    if okd.sum() < 20:
        nan = np.full(w, np.nan)
        return Boundaries(nan, nan.copy(), nan.copy(), np.zeros(w, bool))
    deep = np.interp(np.arange(w), np.where(okd)[0], deep[okd])
    deep = median_filter(deep, size=41, mode="nearest")
    # a bright choroid can pull `deep` below the RPE; the RPE is the brightest
    # band in the window from 200 um above `deep` to just below it
    rpe_band = (yy >= deep[None, :] - 200 * um) & (yy <= deep[None, :] + 20 * um) & ~outside
    rpe = _dp_path(smooth_band, rpe_band, max_jump).astype(float)

    # ---- ILM: strongest continuous dark->bright edge above the outer retina ----
    # vitreous -> RNFL is the largest upward step in brightness; edges inside
    # the outer retina (ELM / IS-OS) are excluded by staying >= 100 um above RPE.
    g_strong = np.zeros_like(smooth_strong)
    k = max(2, int(round(8 * um)))
    g_strong[k:-k] = smooth_strong[2 * k:] - smooth_strong[:-2 * k]
    ilm_band = (yy >= rpe[None, :] - 800 * um) & (yy <= rpe[None, :] - 100 * um) & ~outside
    ilm = _dp_path(np.clip(g_strong, 0, None), ilm_band, max_jump).astype(float)
    grad = np.zeros_like(smooth)
    grad[2:-2] = smooth[4:] - smooth[:-4]                  # + = dark above, bright below

    # ---- BM: strongest bright->dark drop within 40 um below the RPE peak ----
    lo = rpe[None, :]
    hi = rpe[None, :] + 25.0 / axial_um_per_px
    allowed = (yy >= lo) & (yy <= hi)
    bm = _dp_path(np.clip(-grad, 0, None), allowed, max_jump).astype(float)

    for arr in (ilm, rpe, bm):
        arr[~col_valid] = np.nan
    return Boundaries(ilm=ilm, rpe=rpe, bm=bm, valid=col_valid)
