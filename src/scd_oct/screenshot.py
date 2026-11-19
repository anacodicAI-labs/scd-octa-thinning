"""Parse exported OCT report screenshots into a calibrated B-scan.

Supported layout (primary): Heidelberg Spectralis "IR&OCT" export.

    +------------------+-------------------------------+
    | IR fundus 496px  |  B-scan                       |
    |  green box/arrow |                               |
    |  yellow L marker |  |  <- 200 um axial scale bar  |
    +------------------+-------------------------------+
    | date, eye, protocol text                         |

What we read from it:
  * B-scan crop (right panel, rows 0..panel_bottom)
  * axial scale (um / px) from the vertical 200 um scale bar
  * scan line on the fundus (green arrow row, start/end x)
  * yellow L marker: fovea -> 1 mm superior -> 3 mm temporal  (ST point)
  * lateral scale (um / px on the fundus) from the yellow 3 mm segment

Zeiss Cirrus exports have no calibrated scale bar; they are detected and
flagged so the analysis can exclude them (see `vendor` / `calibration`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

FUNDUS_PANEL_PX = 496
SCALE_BAR_UM = 200.0
ST_TEMPORAL_UM = 3000.0
# 30 deg Spectralis field on a 496 px panel; used only when no yellow marker exists.
DEFAULT_FUNDUS_UM_PER_PX = 17.6


@dataclass
class ParsedScreenshot:
    path: str
    vendor: str                      # heidelberg | zeiss | unknown
    calibration: str                 # measured | default | none
    bscan: np.ndarray | None = None  # float32 gray, 0..255
    bscan_x0: int = 0                # B-scan crop offset in the screenshot
    axial_um_per_px: float = float("nan")
    fundus_um_per_px: float = float("nan")
    scan_y: int = -1                 # fundus row of the scan line
    scan_x0: int = -1                # fundus x where the scan starts / ends
    scan_x1: int = -1
    fovea_fundus_x: float = float("nan")
    st_fundus_x: float = float("nan")
    has_yellow_marker: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def lateral_um_per_bscan_px(self) -> float:
        """Lateral um per B-scan column (scan length / number of data columns)."""
        if self.bscan is None or self.scan_x1 <= self.scan_x0:
            return float("nan")
        scan_len_um = (self.scan_x1 - self.scan_x0) * self.fundus_um_per_px
        return scan_len_um / self.bscan.shape[1]

    def fundus_x_to_bscan_col(self, fx: float) -> float:
        """Map a fundus x coordinate on the scan line to a B-scan column."""
        if self.bscan is None or not np.isfinite(fx):
            return float("nan")
        frac = (fx - self.scan_x0) / max(1, self.scan_x1 - self.scan_x0)
        return frac * (self.bscan.shape[1] - 1)


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.int16)


def detect_vendor(rgb: np.ndarray) -> str:
    h, w, _ = rgb.shape
    if h == 596 and w >= 1000:
        return "heidelberg"
    if h > w:
        return "zeiss"
    return "unknown"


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


def _panel_bottom(gray: np.ndarray) -> int:
    rows = np.where(gray[:, 20:200].mean(axis=1) > 15)[0]
    rows = rows[rows < 540]
    return int(rows.max()) if len(rows) else FUNDUS_PANEL_PX - 1


def _axial_scale(rgb: np.ndarray, x0: int, bottom: int) -> float:
    """Length of the vertical 200 um bar at the B-scan bottom-left -> um / px."""
    region = rgb[bottom - 120: bottom + 1, x0: x0 + 60]
    white = (region[..., 0] > 190) & (region[..., 1] > 190) & (region[..., 2] > 190)
    best = 0
    for c in range(white.shape[1]):
        _, n = _longest_run(white[:, c])
        if n > best:
            best = n
    if best < 15:
        return float("nan")
    return SCALE_BAR_UM / best


def _scan_line(rgb: np.ndarray, bottom: int) -> tuple[int, int, int]:
    """Green arrow on the fundus -> (row, x_start, x_end)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    green = (g > 170) & (r < 130) & (b < 130)
    green[:25, :] = False                       # skip "12 / 37" slice counter
    green[:, FUNDUS_PANEL_PX:] = False
    green[bottom + 1:, :] = False
    counts = green.sum(axis=1)
    long_rows = np.where(counts > 0.6 * counts.max())[0] if counts.max() > 0 else np.array([])
    if len(long_rows) == 0:
        return -1, -1, -1
    # group adjacent rows into lines: box top, arrow, box bottom
    groups: list[list[int]] = [[int(long_rows[0])]]
    for y in long_rows[1:]:
        if y - groups[-1][-1] <= 2:
            groups[-1].append(int(y))
        else:
            groups.append([int(y)])
    centers = [int(np.median(gp)) for gp in groups]
    if len(centers) >= 3:
        arrow_y = centers[len(centers) // 2]
    else:
        arrow_y = centers[0]
    xs = np.where(green[arrow_y])[0]
    return arrow_y, int(xs.min()), int(xs.max())


def _yellow_marker(rgb: np.ndarray, bottom: int, eye: str):
    """Yellow L: vertical 1 mm segment at the fovea, horizontal 3 mm segment.

    Returns (fovea_x, st_x, horizontal_len_px) or None.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # JPEG blurs the 1 px line, so use "red and green clearly above blue"
    yel = (r > 140) & (g > 140) & (r - b > 45) & (g - b > 45)
    yel[:, FUNDUS_PANEL_PX:] = False
    yel[bottom + 1:, :] = False
    if yel.sum() < 60:
        return None
    # horizontal segment = longest run in any pair of adjacent rows
    best_row, best_s, best_n = -1, 0, 0
    for y in range(yel.shape[0] - 1):
        s, n = _longest_run(yel[y] | yel[y + 1])
        if n > best_n:
            best_row, best_s, best_n = y, s, n
    # vertical segment = longest run in any pair of adjacent columns
    best_col, best_vn = -1, 0
    for x in range(FUNDUS_PANEL_PX - 1):
        _, n = _longest_run(yel[:, x] | yel[:, x + 1])
        if n > best_vn:
            best_col, best_vn = x, n
    if best_n < 60 or best_vn < 20:
        return None
    left, right = best_s, best_s + best_n - 1
    fovea_x = float(best_col)
    # the ST end is the end of the horizontal segment farther from the fovea column
    st_x = float(left if abs(left - fovea_x) > abs(right - fovea_x) else right)
    return fovea_x, st_x, float(best_n)


def _crop_bscan_heidelberg(gray: np.ndarray, bottom: int) -> tuple[np.ndarray, int]:
    x0 = FUNDUS_PANEL_PX
    # skip the dark separator columns
    while x0 < gray.shape[1] - 10 and gray[:bottom, x0].mean() < 8:
        x0 += 1
    crop = gray[: bottom + 1, x0:].astype(np.float32)
    # trim empty columns at the right edge
    col_std = crop.std(axis=0)
    data_cols = np.where(col_std > 4)[0]
    if len(data_cols):
        crop = crop[:, : data_cols.max() + 1]
    return crop, x0


def parse_heidelberg(path: Path, eye: str) -> ParsedScreenshot:
    rgb = load_rgb(path)
    gray = rgb.mean(axis=2)
    out = ParsedScreenshot(path=str(path), vendor="heidelberg", calibration="measured")
    bottom = _panel_bottom(gray)
    crop, x0 = _crop_bscan_heidelberg(gray, bottom)
    out.bscan_x0 = x0
    out.axial_um_per_px = _axial_scale(rgb, x0, bottom)
    if not np.isfinite(out.axial_um_per_px):
        out.notes.append("axial_scale_bar_not_found")
        out.calibration = "default"
        out.axial_um_per_px = 200.0 / 48.0

    # blank the scale bar + label so it is not mistaken for retina
    crop[bottom - 70:, :70] = 0.0
    out.bscan = crop

    out.scan_y, out.scan_x0, out.scan_x1 = _scan_line(rgb, bottom)
    if out.scan_y < 0:
        out.notes.append("scan_line_not_found")
        out.scan_x0, out.scan_x1 = 0, FUNDUS_PANEL_PX - 1

    marker = _yellow_marker(rgb, bottom, eye)
    if marker is not None:
        out.has_yellow_marker = True
        out.fovea_fundus_x, out.st_fundus_x, hlen = marker
        out.fundus_um_per_px = ST_TEMPORAL_UM / hlen
    else:
        out.fundus_um_per_px = DEFAULT_FUNDUS_UM_PER_PX
        out.notes.append("no_yellow_marker_default_lateral_scale")
    return out


def parse_screenshot(path: Path, eye: str) -> ParsedScreenshot:
    rgb = load_rgb(path)
    vendor = detect_vendor(rgb)
    if vendor == "heidelberg":
        return parse_heidelberg(path, eye)
    out = ParsedScreenshot(path=str(path), vendor=vendor, calibration="none")
    out.notes.append("no_calibrated_scale_bar_excluded")
    return out
