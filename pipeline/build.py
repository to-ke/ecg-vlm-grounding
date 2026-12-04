import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import wfdb
from PIL import Image, ImageDraw

from pipeline.contract import Dataset, ImageRef, Measure, Sample, Source, Split
from pipeline.grounding import GroundingContext, grounding_samples
from pipeline.labels import consistent_beats, fiducial_path, load_fiducials
from pipeline.render import Rendered, load_signal, render_distorted, render_records
from pipeline.sources import DATA, PTBXL, PTBXL_PLUS, load_ptbxl_database
from pipeline.splits import MANIFEST, load_manifest
from pipeline.templates import RecordContext, perception_samples
from pipeline.validate import validate_paths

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


def grounding_context(r: Rendered, source: Source, image: ImageRef, id_prefix: str,
                      rng: random.Random) -> GroundingContext:
    signal, leads, fs = load_signal(r.ecg_id)
    fid = load_fiducials(r.ecg_id)
    fid = fid.set_index(["ecg_id", "lead", "beat"]).loc[consistent_beats(fid)].reset_index()
    return GroundingContext(source=source, image=image, render=r.render, id_prefix=id_prefix, fiducials=fid,
                            signal=signal, leads=leads, fs=fs, rng=rng)


def build_samples(ids: list[int], out_dir: Path, seed: int = 0, perception: bool = True,
                  grounding: bool = True, distort: bool = False) -> tuple[Path, list[Rendered]]:
    manifest = load_manifest(MANIFEST)
    measurements = load_measurements()
    db = load_ptbxl_database(PTBXL)
    qrs = agreed_qrs_counts(ids)
    rendered = (render_distorted if distort else render_records)(ids, out_dir / "images", {i: i for i in ids})
    samples = []
    for r in rendered:
        source = ptbxl_source(f"{r.ecg_id:05d}", manifest)
        image = image_ref(r.image, out_dir)
        rng = random.Random(seed * 1_000_003 + r.ecg_id)
        id_prefix = f"ptbxl_{source.record_id}__s{r.render.seed}{'_d' if distort else ''}"
        if perception:
            samples += perception_samples(RecordContext(
                ecg_id=r.ecg_id, source=source, image=image, render=r.render, id_prefix=id_prefix,
                measurements=measurements.get(r.ecg_id, {}), scp_codes=tuple(db.loc[r.ecg_id, "scp_codes"]),
                qrs_count=qrs.get(r.ecg_id), rng=rng))
        if grounding:
            samples += grounding_samples(grounding_context(r, source, image, id_prefix, rng))
    path = out_dir / "samples.jsonl"
    write_samples(samples, path)
    return path, rendered


def draw_targets(sample: Sample, jsonl_dir: Path, out: Path) -> None:
    im = Image.open(jsonl_dir / sample.image.path).convert("RGB")
    d = ImageDraw.Draw(im)
    for t in sample.targets:
        if t.kind == "box":
            d.rectangle(t.box_px, outline=(0, 0, 255), width=2)
        else:
            x, y = t.xy_px
            d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(255, 0, 255), width=2)
    d.multiline_text((20, 20), f"{sample.question.text}\n{sample.answer.text}", fill=(0, 0, 0))
    im.save(out)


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
    ap.add_argument("--out", type=Path, default=SAMPLES / "check")
    ap.add_argument("--only", choices=("perception", "grounding"))
    ap.add_argument("--overlays", type=int, default=0, help="draw targets of this many random samples")
    ap.add_argument("--distort", action="store_true", help="render with effects and a random homography")
    args = ap.parse_args()
    manifest = load_manifest(MANIFEST)
    ids = pick_records(manifest, load_measurements(), args.split, args.records, args.seed)
    path, rendered = build_samples(ids, args.out, args.seed, perception=args.only != "grounding",
                                   grounding=args.only != "perception", distort=args.distort)
    issues = validate_paths([path], manifest)
    total = sum(1 for _ in path.open(encoding="utf-8"))
    print(f"{len(rendered)} records rendered, {total} samples -> {path}")
    print(summarize(path).to_string())
    print(f"validator issues: {len(issues)}")
    for i in issues[:20]:
        print(i)
    with_targets = [s for s in (Sample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines())
                    if s.targets]
    overlay_dir = args.out / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    for s in random.Random(args.seed).sample(with_targets, min(args.overlays, len(with_targets))):
        draw_targets(s, args.out, overlay_dir / f"{s.sample_id}.png")


if __name__ == "__main__":
    main()
