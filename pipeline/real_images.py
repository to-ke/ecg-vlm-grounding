import argparse
import csv
import hashlib
import io
import os
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

from pipeline.build import SAMPLES, agreed_qrs_counts, load_measurements, write_samples
from pipeline.contract import Dataset, ImageRef, Sample, Source, Split
from pipeline.exclusions import ECG_IMAGE_DB_ZIP, HttpRangeFile
from pipeline.sources import PTBXL, RAW, load_ptbxl_database, record_id
from pipeline.splits import MANIFEST, load_manifest
from pipeline.templates import RecordContext, perception_samples
from pipeline.validate import validate_paths

ECG_IMAGE_DB = RAW / "ecg-image-database"
LOCAL_IMAGE = re.compile(r"^D0_(\d{6})_(\d{2})\.(png|jpe?g)$", re.IGNORECASE)
D0_MEMBER = re.compile(r"(?:^|/)D0_(\d{6})/D0_\d{6}_(\d{2})\.(png|jpe?g)$", re.IGNORECASE)
VARIANTS = {
    "02": "digital",
    "04": "scan_color",
    "05": "scan_grayscale",
    "06": "photo_phone",
    "07": "photo_monitor",
    "10": "photo_stain_damage",
    "11": "photo_mold_damage",
    "12": "scan_color_mold_damage",
    "13": "scan_grayscale_mold_damage",
    "15": "digital_green_grid",
}


def open_zip(url: str = ECG_IMAGE_DB_ZIP) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))


def d0_members(z: zipfile.ZipFile) -> dict[int, list[zipfile.ZipInfo]]:
    out: dict[int, list[zipfile.ZipInfo]] = {}
    for info in z.infolist():
        if (m := D0_MEMBER.search(info.filename)) and m.group(2) in VARIANTS:
            out.setdefault(int(m.group(1)), []).append(info)
    return out


def test_fold(ecg_ids) -> list[int]:
    manifest = load_manifest(MANIFEST)
    return sorted(i for i in ecg_ids if manifest[record_id(i)].split is Split.test)


def fetch(records: int, seed: int, dest: Path = ECG_IMAGE_DB) -> list[Path]:
    members = d0_members(open_zip())
    members = {i: members[i] for i in test_fold(members)}
    chosen = sorted(random.Random(seed).sample(sorted(members), min(records, len(members))))
    written = []
    for ecg_id in chosen:
        z = open_zip()
        for info in members[ecg_id]:
            target = dest / Path(info.filename).name
            if not target.exists() or target.stat().st_size != info.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info.filename))
            written.append(target)
    return written


def local_images(src: Path = ECG_IMAGE_DB) -> dict[int, list[tuple[str, Path]]]:
    out: dict[int, list[tuple[str, Path]]] = {}
    for path in sorted(src.glob("D0_*")):
        if (m := LOCAL_IMAGE.match(path.name)) and m.group(2) in VARIANTS:
            out.setdefault(int(m.group(1)), []).append((m.group(2), path))
    return out


def image_ref(path: Path, jsonl_dir: Path) -> ImageRef:
    with Image.open(path) as im:
        w, h = im.size
    return ImageRef(path=Path(os.path.relpath(path, jsonl_dir)).as_posix(), width_px=w, height_px=h,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def synthetic_sample_id(sample_id: str, ecg_id: int) -> str:
    template = sample_id.split("__", 1)[1]
    return f"ptbxl_{record_id(ecg_id)}__s{ecg_id}__{template}"


def build_real(out_dir: Path, seed: int = 0, src: Path = ECG_IMAGE_DB) -> tuple[Path, list[tuple[str, str]]]:
    manifest = load_manifest(MANIFEST)
    measurements = load_measurements()
    db = load_ptbxl_database(PTBXL)
    local = local_images(src)
    images = {i: local[i] for i in test_fold(local) if i in measurements}
    qrs = agreed_qrs_counts(sorted(images))
    samples, pairs = [], []
    for ecg_id, variants in sorted(images.items()):
        patient = manifest[record_id(ecg_id)].patient_id
        for variant, path in variants:
            source = Source(dataset=Dataset.ecg_image_db, record_id=f"D0_{ecg_id:06d}_{variant}", patient_id=patient,
                            strat_fold=None, split=Split.test)
            ctx = RecordContext(
                ecg_id=ecg_id, source=source, image=image_ref(path, out_dir), render=None,
                id_prefix=f"ecgdb_{ecg_id:06d}_{variant}", measurements=measurements[ecg_id],
                scp_codes=tuple(db.loc[ecg_id, "scp_codes"]), qrs_count=qrs.get(ecg_id),
                rng=random.Random(seed * 1_000_003 + ecg_id))
            for s in perception_samples(ctx):
                tagged = s.model_copy(update={"tags": [*s.tags, f"degradation:{VARIANTS[variant]}"]})
                samples.append(tagged)
                pairs.append((tagged.sample_id, synthetic_sample_id(tagged.sample_id, ecg_id)))
    path = out_dir / "samples.jsonl"
    write_samples(samples, path)
    with open(out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["real_sample_id", "synthetic_sample_id"])
        w.writerows(pairs)
    return path, pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Download ECG-Image-Database D0 images and build real-image test samples.")
    ap.add_argument("--fetch", type=int, default=0, help="download images for this many records first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SAMPLES / "real_check")
    args = ap.parse_args()
    if args.fetch:
        print(f"{len(fetch(args.fetch, args.seed))} images in {ECG_IMAGE_DB}")
    path, pairs = build_real(args.out, args.seed)
    rows = [Sample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    manifest = load_manifest(MANIFEST)
    records = {int(r.source.record_id.split("_")[1]) for r in rows}
    in_train_pool = [i for i in records if (m := manifest[record_id(i)]).split is Split.train and not m.excluded]
    print(f"{len(rows)} samples from {len(records)} records -> {path}")
    print("per degradation:", dict(Counter(t for r in rows for t in r.tags if t.startswith("degradation:"))))
    print("per task:", dict(Counter(r.task.value for r in rows)))
    print("records in the training pool:", len(in_train_pool))
    print("validator issues:", len(validate_paths([path])))


if __name__ == "__main__":
    main()
