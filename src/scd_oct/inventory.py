"""Build the image index and join it with the clinical label sheet.

File naming used by the clinical team:

    <root>/<patient>/pt<patient>_<OD|OS>_<foveal|ST>[_<initial|final>].<jpg|png>

Label sheet (labels_template.xlsx): one row per patient x eye x visit with
columns "Initial or final?", subject_id, eye, label (Normal/Abnormal),
gradable, device_vendor.

A file without a visit suffix belongs to a patient with a single visit; it is
matched to that eye's only label row.

Usage:
    python -m scd_oct.inventory --data-root <dir> --labels-xlsx <xlsx> --out results/index.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

NAME_RX = re.compile(
    r"pt(\d+)_(OD|OS)_(foveal|fovea|ST)(?:_(initial|final))?\.(jpg|jpeg|png)$",
    re.IGNORECASE,
)


def scan_images(data_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file():
            continue
        m = NAME_RX.search(path.name)
        if not m:
            continue
        subj, eye, loc, visit, _ = m.groups()
        rows.append(
            {
                "subject_id": int(subj),
                "eye": eye.upper(),
                "location": "foveal" if loc.lower().startswith("fov") else "ST",
                "visit": visit.lower() if visit else "single",
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)


def load_labels(xlsx: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx)
    keep = {
        "Initial or final?": "visit",
        "subject_id": "subject_id",
        "eye": "eye",
        "label": "label",
        "gradable": "gradable",
        "device_vendor": "device_vendor_sheet",
    }
    df = df[[c for c in keep if c in df.columns]].rename(columns=keep)
    df = df.dropna(subset=["subject_id", "eye"])
    df["subject_id"] = df["subject_id"].astype(int)
    df["eye"] = df["eye"].astype(str).str.upper().str.strip()
    df["visit"] = df["visit"].astype(str).str.lower().str.strip()
    lab = df["label"].astype(str).str.lower().str.strip()
    df["y"] = lab.map({"abnormal": 1, "normal": 0})
    return df


def join(images: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    img = images.copy()
    # single-visit files -> the eye's only label row
    n_rows = labels.groupby(["subject_id", "eye"]).size().rename("n_label_rows")
    img = img.merge(n_rows, on=["subject_id", "eye"], how="left")
    single = (img["visit"] == "single") & (img["n_label_rows"] == 1)
    only_visit = labels.drop_duplicates(["subject_id", "eye"], keep=False)[["subject_id", "eye", "visit"]]
    img = img.merge(only_visit.rename(columns={"visit": "only_visit"}), on=["subject_id", "eye"], how="left")
    img["visit_matched"] = img["visit"]
    img.loc[single, "visit_matched"] = img.loc[single, "only_visit"]
    out = img.merge(
        labels,
        left_on=["subject_id", "eye", "visit_matched"],
        right_on=["subject_id", "eye", "visit"],
        how="left",
        suffixes=("", "_label"),
    )
    out = out.drop(columns=["visit_label", "only_visit", "n_label_rows"])
    out["has_label"] = out["y"].notna()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--labels-xlsx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    images = scan_images(args.data_root)
    labels = load_labels(args.labels_xlsx)
    idx = join(images, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(args.out, index=False)

    lab_keys = set(map(tuple, labels[["subject_id", "eye", "visit"]].values.tolist()))
    img_keys = set(map(tuple, idx.loc[idx.has_label, ["subject_id", "eye", "visit_matched"]].values.tolist()))
    missing = sorted(lab_keys - img_keys)

    print(f"Wrote {args.out}")
    print(f"images: {len(idx)}  labelled: {int(idx.has_label.sum())}  "
          f"subjects with images: {idx.subject_id.nunique()}  labelled subjects: {idx.loc[idx.has_label, 'subject_id'].nunique()}")
    print(f"label rows: {len(labels)}  label rows with no image: {len(missing)}")
    for k in missing:
        print(f"  no image for label row: pt{k[0]} {k[1]} {k[2]}")
    labelled_subj = set(labels["subject_id"].tolist())
    unl = sorted(set(idx.loc[~idx.has_label, "subject_id"].tolist()) - labelled_subj)
    print(f"subjects with images but no labels at all: {unl}")
    part = idx[~idx.has_label & idx.subject_id.isin(labelled_subj)]
    for _, r in part.drop_duplicates(["subject_id", "eye", "visit"]).iterrows():
        print(f"  image without label row: pt{r.subject_id} {r.eye} {r.visit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
