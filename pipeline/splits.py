import argparse
import csv
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pipeline.contract import Split, ptbxl_split
from pipeline.sources import DATA, PTBXL, load_ptbxl_database, record_id

MANIFEST = DATA / "manifests" / "split_manifest.csv"
COLUMNS = ["record_id", "patient_id", "strat_fold", "split", "excluded", "exclusion_reason"]
PTBXL_RECORDS = 21799


@dataclass(frozen=True)
class ManifestRow:
    patient_id: str
    strat_fold: int
    split: Split
    excluded: bool
    exclusion_reason: str


Manifest = dict[str, ManifestRow]


PATIENT_SUFFIX = "_patient"


def with_patient_reasons(db: pd.DataFrame, exclusions: Mapping[str, Collection[int]]) -> dict[str, set[int]]:
    out = {r: set(ids) for r, ids in exclusions.items()}
    for reason, ids in exclusions.items():
        patients = set(db.loc[db.index.intersection(list(ids)), "patient_id"])
        siblings = set(db.index[db["patient_id"].isin(patients)]) - set(ids)
        out[reason + PATIENT_SUFFIX] = siblings
    return out


def build_manifest(db: pd.DataFrame, exclusions: Mapping[str, Collection[int]]) -> pd.DataFrame:
    exclusions = with_patient_reasons(db, exclusions)
    reasons = {
        ecg_id: ";".join(sorted(r for r, ids in exclusions.items() if ecg_id in ids)) for ecg_id in db.index
    }
    return pd.DataFrame({
        "record_id": [record_id(i) for i in db.index],
        "patient_id": db["patient_id"].astype(int).astype(str).values,
        "strat_fold": db["strat_fold"].astype(int).values,
        "split": [ptbxl_split(f).value for f in db["strat_fold"]],
        "excluded": [bool(reasons[i]) for i in db.index],
        "exclusion_reason": [reasons[i] for i in db.index],
    })[COLUMNS]


def leakage_problems(m: pd.DataFrame, expected_records: int | None = PTBXL_RECORDS) -> list[str]:
    problems = []
    splits_per_patient = m.groupby("patient_id")["split"].nunique()
    if (shared := splits_per_patient[splits_per_patient > 1]).any():
        problems.append(f"{len(shared)} patients appear in more than one split, e.g. {list(shared.index[:5])}")
    if m["record_id"].duplicated().any():
        problems.append("record_id is not unique")
    if expected_records is not None and len(m) != expected_records:
        problems.append(f"{len(m)} records, the PTB-XL release has {expected_records}")
    if (m["excluded"] != (m["exclusion_reason"] != "")).any():
        problems.append("excluded and exclusion_reason disagree")
    return problems


def exclusion_counts(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for reason in sorted({r for rs in m["exclusion_reason"] if rs for r in rs.split(";")}):
        hit = m["exclusion_reason"].str.split(";").map(lambda rs, r=reason: r in rs)
        rows.append((reason, int(hit.sum()), *(int((hit & (m["split"] == s.value)).sum()) for s in Split)))
    rows.append(("any", int(m["excluded"].sum()), *(int((m["excluded"] & (m["split"] == s.value)).sum()) for s in Split)))
    return pd.DataFrame(rows, columns=["reason", "records", *(s.value for s in Split)])


def load_manifest(path: Path = MANIFEST) -> Manifest:
    with open(path, newline="", encoding="utf-8") as f:
        return {
            r["record_id"]: ManifestRow(
                r["patient_id"], int(r["strat_fold"]), Split(r["split"]), r["excluded"] == "True", r["exclusion_reason"]
            )
            for r in csv.DictReader(f)
        }


def read_id_list(path: Path) -> set[int]:
    return {int(line) for line in path.read_text(encoding="utf-8").split() if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the PTB-XL split manifest with exclusions.")
    ap.add_argument("--exclude", nargs=2, action="append", default=[], metavar=("REASON", "ID_FILE"),
                    help="a file of PTB-XL ecg_ids, one per line, to exclude under REASON")
    ap.add_argument("--out", type=Path, default=MANIFEST)
    args = ap.parse_args()
    exclusions = {reason: read_id_list(Path(path)) for reason, path in args.exclude}
    m = build_manifest(load_ptbxl_database(PTBXL), exclusions)
    if problems := leakage_problems(m):
        raise SystemExit("manifest failed: " + "; ".join(problems))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(args.out, index=False)
    print(f"{len(m)} records, {m['patient_id'].nunique()} patients -> {args.out}")
    print(m["split"].value_counts().to_string())
    print(exclusion_counts(m).to_string(index=False))


if __name__ == "__main__":
    main()
