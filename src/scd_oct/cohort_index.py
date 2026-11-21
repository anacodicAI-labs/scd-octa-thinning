"""Build an image index for the second cohort (cropped B-scan exports).

Layout:
    <root>/<any subfolder>/<patient>-<k>.jpeg        k = 1..4
    <root>/<any subfolder>/<labels>.xlsx             one row per patient

The label sheet names the scan positions in its column headers:

    1 = OD fovea
    2 = OD superior temporal point   (3 mm temporal, 1 mm superior to fovea)
    3 = OS fovea
    4 = OS superior temporal point

Each cell is normal / thinning / excluded.

Usage:
    python -m scd_oct.cohort_index --root <dir> --labels <xlsx> --out <index.csv>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

SCAN_MAP = {
    1: ("OD", "foveal"),
    2: ("OD", "ST"),
    3: ("OS", "foveal"),
    4: ("OS", "ST"),
}
NAME_RE = re.compile(r"^(\d+)-([1-4])$")


def read_labels(xlsx: Path) -> pd.DataFrame:
    """Wide label sheet -> one row per (patient, scan)."""
    raw = pd.read_excel(xlsx)
    id_col = raw.columns[0]
    rows = []
    for _, r in raw.iterrows():
        for k, col in enumerate(raw.columns[1:5], start=1):
            value = str(r[col]).strip().lower()
            rows.append(
                {
                    "subject_id": str(r[id_col]).strip(),
                    "scan": k,
                    "label": value,
                    "label_header": str(col),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="directory holding the images")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    files = []
    for p in sorted(args.root.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        m = NAME_RE.match(p.stem)
        if not m:
            print(f"  skipped (name not <patient>-<scan>): {p.name}")
            continue
        scan = int(m.group(2))
        eye, location = SCAN_MAP[scan]
        files.append(
            {
                "subject_id": m.group(1),
                "scan": scan,
                "eye": eye,
                "location": location,
                # one visit per patient in this cohort; the column keeps the
                # table compatible with the shared training code
                "visit_matched": True,
                "path": str(p.resolve()),
            }
        )
    idx = pd.DataFrame(files)

    lab = read_labels(args.labels)
    idx = idx.merge(lab, on=["subject_id", "scan"], how="left")
    idx["has_label"] = idx["label"].isin(["normal", "thinning"])
    idx["y"] = (idx["label"] == "thinning").astype(int).where(idx["has_label"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({len(idx)} images, {idx.subject_id.nunique()} patients)")
    print(idx.groupby(["location", "label"]).size().to_string())
    missing = idx[~idx["has_label"]]
    if len(missing):
        print(f"\nwithout a usable label: {len(missing)}")
        print(missing["label"].value_counts(dropna=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
