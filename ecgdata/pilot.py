import argparse
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from ecgdata.build import SAMPLES, build_perception, load_measurements, pick_records, write_samples
from ecgdata.contract import Sample, Split, Task
from ecgdata.splits import MANIFEST, load_manifest
from ecgdata.validate import validate_paths

PILOT_DIR = Path(__file__).resolve().parents[1] / "contract" / "pilot"
PER_TASK = 25
MIN_PER_TASK = 10


def select(samples: list[Sample], per_task: int, seed: int) -> list[Sample]:
    rng = random.Random(seed)
    by_task: dict[Task, list[Sample]] = defaultdict(list)
    for s in samples:
        by_task[s.task].append(s)
    chosen = []
    for task in sorted(by_task, key=lambda t: t.value):
        pool = by_task[task]
        chosen += sorted(rng.sample(pool, min(per_task, len(pool))), key=lambda s: s.sample_id)
    return chosen


def freeze(samples: list[Sample], src_dir: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "images").mkdir(parents=True)
    for path in sorted({s.image.path for s in samples}):
        shutil.copy(src_dir / path, dest / path)
    out = dest / "samples.jsonl"
    write_samples(samples, out)
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and freeze the zero-shot pilot question set.")
    ap.add_argument("--records", type=int, default=50)
    ap.add_argument("--per-task", type=int, default=PER_TASK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path, default=SAMPLES / "pilot_build")
    ap.add_argument("--out", type=Path, default=PILOT_DIR)
    args = ap.parse_args()

    manifest = load_manifest(MANIFEST)
    ids = pick_records(manifest, load_measurements(), Split.test, args.records, args.seed)
    built, _ = build_perception(ids, args.work, args.seed)
    samples = [Sample.model_validate_json(line) for line in built.read_text(encoding="utf-8").splitlines() if line]
    pilot = freeze(select(samples, args.per_task, args.seed), args.work, args.out)

    frozen = [Sample.model_validate_json(line) for line in pilot.read_text(encoding="utf-8").splitlines() if line]
    per_task = Counter(s.task.value for s in frozen)
    issues = validate_paths([pilot], manifest)
    records = {s.source.record_id for s in frozen}
    print(f"{len(frozen)} questions from {len(records)} records -> {pilot}")
    print(dict(sorted(per_task.items())))
    print("min per task:", min(per_task.values()), "| tasks:", len(per_task), "| validator issues:", len(issues))
    print("all test and not excluded:", all(manifest[r].split is Split.test and not manifest[r].excluded for r in records))
    print("samples.jsonl sha256:", file_sha256(pilot))


if __name__ == "__main__":
    main()
