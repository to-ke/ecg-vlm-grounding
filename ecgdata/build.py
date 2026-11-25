import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import wfdb
from PIL import Image

from ecgdata.contract import Dataset, ImageRef, Measure, Sample, Source, Split
from ecgdata.labels import fiducial_path
from ecgdata.render import Rendered, render_records
from ecgdata.sources import DATA, PTBXL, PTBXL_PLUS, load_ptbxl_database
from ecgdata.splits import MANIFEST, load_manifest
from ecgdata.templates import RecordContext, perception_samples
from ecgdata.validate import validate_paths

LABELS = DATA / "labels"
SAMPLES = DATA / "samples"
RHYTHM_LEAD = "II"


def load_measurements(path: Path = LABELS / "measurements.parquet") -> dict[int, dict[tuple[Measure, str], float]]:
    m = pd.read_parquet(path)
    m = m[m["value"].notna()]
    out: dict[int, dict[tuple[Measure, str], float]] = {}
    for ecg_id, measure, lead, value in m[["ecg_id", "measure", "lead", "value"]].itertuples(index=False):
        out.setdefault(int(ecg_id), {})[(Measure(measure), lead)] = float(value)
    return out


def agreed_qrs_counts(ecg_ids, root: Path = PTBXL_PLUS) -> dict[int, int]:
    twelve_sl = pd.read_csv(root / "features" / "12sl_features.csv", usecols=["ecg_id", "QRS_Count_Global"])
    twelve_sl = twelve_sl.set_index("ecg_id")["QRS_Count_Global"]
    out = {}
    for ecg_id in ecg_ids:
        path = fiducial_path(ecg_id, RHYTHM_LEAD, root)
        if not path.with_suffix(".atr").exists() or ecg_id not in twelve_sl.index:
            continue
        ann = wfdb.rdann(str(path), "atr")
        ecgdeli = sum(note == "R peak" for note in ann.aux_note)
        if ecgdeli == twelve_sl[ecg_id]:
            out[ecg_id] = ecgdeli
    return out


def image_ref(path: Path, jsonl_dir: Path) -> ImageRef:
    with Image.open(path) as im:
        w, h = im.size
    return ImageRef(path=path.relative_to(jsonl_dir).as_posix(), width_px=w, height_px=h,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def ptbxl_source(record_id: str, manifest) -> Source:
    row = manifest[record_id]
    return Source(dataset=Dataset.ptbxl, record_id=record_id, patient_id=row.patient_id,
                  strat_fold=row.strat_fold, split=row.split)


def pick_records(manifest, measurements, split: Split, n: int, seed: int) -> list[int]:
    eligible = sorted(int(rid) for rid, row in manifest.items()
                      if row.split is split and not row.excluded and int(rid) in measurements)
    return sorted(random.Random(seed).sample(eligible, min(n, len(eligible))))


def write_samples(samples: list[Sample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(s.model_dump_json() + "\n" for s in samples)


def build_perception(ids: list[int], out_dir: Path, seed: int = 0) -> tuple[Path, list[Rendered]]:
    manifest = load_manifest(MANIFEST)
    measurements = load_measurements()
    db = load_ptbxl_database(PTBXL)
    qrs = agreed_qrs_counts(ids)
    rendered = render_records(ids, out_dir / "images", {i: i for i in ids})
    samples = []
    for r in rendered:
        ctx = RecordContext(
            ecg_id=r.ecg_id,
            source=ptbxl_source(f"{r.ecg_id:05d}", manifest),
            image=image_ref(r.image, out_dir),
            render=r.render,
            measurements=measurements.get(r.ecg_id, {}),
            scp_codes=tuple(db.loc[r.ecg_id, "scp_codes"]),
            qrs_count=qrs.get(r.ecg_id),
            rng=random.Random(seed * 1_000_003 + r.ecg_id),
        )
        samples += perception_samples(ctx)
    path = out_dir / "samples.jsonl"
    write_samples(samples, path)
    return path, rendered


def summarize(path: Path) -> pd.DataFrame:
    rows = [Sample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    tasks = Counter(s.task.value for s in rows)
    near = Counter(s.task.value for s in rows if "near_cutoff" in s.tags)
    return pd.DataFrame({"samples": tasks, "near_cutoff": near}).fillna(0).astype(int).assign(
        near_share=lambda d: (d.near_cutoff / d.samples).round(3)).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build templated perception samples from PTB-XL records.")
    ap.add_argument("--split", type=Split, default=Split.train)
    ap.add_argument("--records", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SAMPLES / "perception_check")
    args = ap.parse_args()
    manifest = load_manifest(MANIFEST)
    ids = pick_records(manifest, load_measurements(), args.split, args.records, args.seed)
    path, rendered = build_perception(ids, args.out, args.seed)
    issues = validate_paths([path], manifest)
    total = sum(1 for _ in path.open(encoding="utf-8"))
    print(f"{len(rendered)} records rendered, {total} samples -> {path}")
    print(summarize(path).to_string())
    print(f"validator issues: {len(issues)}")
    for i in issues[:20]:
        print(i)


if __name__ == "__main__":
    main()
