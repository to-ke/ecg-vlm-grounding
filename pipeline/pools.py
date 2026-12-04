import argparse
import hashlib
import json
import random
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.build import build_samples, load_measurements, write_samples
from pipeline.contract import Sample, Split, Task
from pipeline.grounding import on_page
from pipeline.sources import DATA
from pipeline.splits import MANIFEST, load_manifest
from pipeline.validate import validate_paths

POOLS = DATA / "pools"
SHARD_RECORDS = 400
DISTORTED_RECORDS = {Split.train: 8000, Split.val: 1000, Split.test: 1000}
POOL_FILES = {"diagnosis": lambda s: s.task is Task.diagnosis, "perception": lambda s: s.task is not Task.diagnosis}


def pool_records(manifest, measurements, split: Split) -> list[int]:
    return sorted(int(rid) for rid, row in manifest.items()
                  if row.split is split and int(rid) in measurements and not (split is Split.train and row.excluded))


def plan_shards(manifest, measurements, seed: int) -> list[tuple[Split, str, list[int]]]:
    shards = []
    for split in Split:
        ids = pool_records(manifest, measurements, split)
        distorted = sorted(random.Random(seed).sample(ids, min(DISTORTED_RECORDS[split], len(ids))))
        for variant, chosen in (("clean", ids), ("distorted", distorted)):
            shards += [(split, variant, chosen[i:i + SHARD_RECORDS]) for i in range(0, len(chosen), SHARD_RECORDS)]
    return shards


def shard_dir(root: Path, split: Split, variant: str, k: int) -> Path:
    return root / split.value / variant / f"shard_{k:03d}"


def build_shards(root: Path, seed: int, dest: Path | None = None, skip: frozenset[str] = frozenset()) -> None:
    manifest = load_manifest(MANIFEST)
    measurements = load_measurements()
    counters: Counter = Counter()
    for split, variant, ids in plan_shards(manifest, measurements, seed):
        k = counters[(split, variant)]
        counters[(split, variant)] += 1
        out = shard_dir(root, split, variant, k)
        archive = shard_archive(root, out, dest or root)
        if (out / "done").exists() or archive.name in skip or (dest and archive.exists()):
            continue
        start = time.perf_counter()
        build_samples(ids, out, seed, distort=variant == "distorted")
        (out / "done").write_text(json.dumps({"records": len(ids), "seconds": round(time.perf_counter() - start, 1)}))
        if dest:
            pack_shard(root, out, dest)
        print(f"{split.value}/{variant}/shard_{k:03d}: {len(ids)} records in {time.perf_counter() - start:.0f} s",
              flush=True)


def targets_on_page(s: Sample) -> bool:
    corners = [t.xy_px if t.kind == "point" else t.box_px for t in s.targets]
    return all(on_page(s.image, x, y) for c in corners for x, y in zip(c[::2], c[1::2]))


def merge(root: Path) -> dict[str, Path]:
    written = {}
    for split in Split:
        split_root = root / split.value
        pools: dict[str, list[Sample]] = defaultdict(list)
        for samples_file in sorted(split_root.glob("*/shard_*/samples.jsonl")):
            prefix = samples_file.parent.relative_to(split_root).as_posix()
            for line in samples_file.read_text(encoding="utf-8").splitlines():
                s = Sample.model_validate_json(line)
                if not targets_on_page(s):
                    print("dropped, target off the page:", s.sample_id)
                    continue
                s = s.model_copy(update={"image": s.image.model_copy(update={"path": f"{prefix}/{s.image.path}"})})
                for name, keep in POOL_FILES.items():
                    if keep(s):
                        pools[name].append(s)
        for name, samples in pools.items():
            path = split_root / f"{name}.jsonl"
            write_samples(samples, path)
            written[f"{split.value}/{name}"] = path
    return written


def gemini_input(root: Path, split: Split, n: int, seed: int) -> Path:
    lines = [line for name in POOL_FILES
             for line in (root / split.value / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    path = root / split.value / "gemini_input.jsonl"
    chosen = random.Random(seed).sample(lines, min(n, len(lines)))
    path.write_text("".join(line + "\n" for line in chosen), encoding="utf-8", newline="\n")
    return path


def patient_leaks(paths: list[Path]) -> list[str]:
    splits: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = json.loads(line)["source"]
            if s["dataset"] == "ptbxl":
                splits[s["patient_id"]].add(s["split"])
    return [f"patient {p} in {sorted(v)}" for p, v in splits.items() if len(v) > 1]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(root: Path) -> dict:
    out = {}
    for path in sorted(p for p in root.rglob("*.jsonl")
                       if p.name != "gemini_input.jsonl" and not p.parent.name.startswith("shard_")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        out[path.relative_to(root).as_posix()] = {
            "samples": len(rows), "sha256": file_sha256(path),
            "images": len({r["image"]["path"] for r in rows}),
            "per_task": dict(Counter(r["task"] for r in rows)),
            "per_split": dict(Counter(r["source"]["split"] for r in rows)),
            "per_wording": dict(Counter(r["question"]["wording"] for r in rows)),
            "with_reasoning": sum(r["reasoning"] is not None for r in rows),
        }
    return out


def shard_archive(root: Path, shard: Path, dest: Path) -> Path:
    return dest / ("_".join(shard.relative_to(root).parts) + ".tar")


def pack_shard(root: Path, shard: Path, dest: Path) -> Path:
    target = shard_archive(root, shard, dest)
    if not target.exists():
        dest.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with tarfile.open(partial, "w") as tar:
            tar.add(shard, arcname=shard.relative_to(root).as_posix())
        partial.rename(target)
    return target


def restore(root: Path, dest: Path) -> list[Path]:
    restored = []
    for archive in sorted(dest.glob("*.tar")):
        shard = root.joinpath(*archive.stem.split("_", 2))
        if not (shard / "done").exists():
            with tarfile.open(archive) as tar:
                tar.extractall(root, filter="data")
            restored.append(shard)
    return restored


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the frozen train, val and test pools in resumable shards.")
    ap.add_argument("step", choices=("plan", "build", "restore", "merge", "gemini-input", "check", "stats"))
    ap.add_argument("--root", type=Path, default=POOLS)
    ap.add_argument("--dest", type=Path, help="folder (e.g. on Drive) that keeps one archive per finished shard")
    ap.add_argument("--skip", type=Path, help="build: file listing archive names (one per line) already kept elsewhere")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gemini", nargs=2, action="append", metavar=("SPLIT", "N"), default=[],
                    help="gemini-input: sample N questions of SPLIT for Gemini")
    args = ap.parse_args()
    if args.step == "plan":
        shards = plan_shards(load_manifest(MANIFEST), load_measurements(), args.seed)
        print(Counter((s.value, v) for s, v, _ in shards))
        print({f"{s.value}/{v}": n for (s, v), n in Counter(
            (s, v) for s, v, ids in shards for _ in ids).items()})
    elif args.step == "build":
        skip = frozenset(args.skip.read_text(encoding="utf-8").split()) if args.skip else frozenset()
        build_shards(args.root, args.seed, args.dest, skip)
    elif args.step == "restore":
        for shard in restore(args.root, args.dest):
            print("restored", shard)
    elif args.step == "merge":
        for name, path in merge(args.root).items():
            print(name, sum(1 for _ in path.open(encoding="utf-8")), path)
    elif args.step == "gemini-input":
        for split, n in args.gemini:
            print(gemini_input(args.root, Split(split), int(n), args.seed))
    elif args.step == "check":
        paths = sorted(p for p in args.root.glob("*/*.jsonl") if p.name != "gemini_input.jsonl")
        issues = validate_paths(paths, load_manifest(MANIFEST))
        print("validator issues:", len(issues))
        for i in issues[:20]:
            print(i)
        leaks = patient_leaks(paths)
        print("patients in more than one split:", len(leaks), leaks[:5])
    elif args.step == "stats":
        (args.root / "stats.json").write_text(json.dumps(stats(args.root), indent=1), encoding="utf-8")
        print(args.root / "stats.json")


if __name__ == "__main__":
    main()
