import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator

from PIL import Image
from pydantic import ValidationError

from pipeline.contract import (
    GROUP_ROLES,
    MEASURES,
    TASKS,
    VALUE_CHECKS,
    BoxTarget,
    Dataset,
    PointTarget,
    Sample,
    Split,
    Unit,
    extract_coords,
    ptbxl_split,
    signal_box_to_pixel_box,
    signal_to_pixel,
    target_to_model_coords,
)
from pipeline.splits import Manifest, load_manifest

MAPPING_TOL_PX = 0.5
CODEC_TOL_UNITS = 1
REASONING_TOL = {Unit.mV: 0.005}
DEFAULT_REASONING_TOL = 0.5


class Code(str, Enum):
    E01 = "E01"
    E02 = "E02"
    E03 = "E03"
    E04 = "E04"
    E05 = "E05"
    E06 = "E06"
    E07 = "E07"
    E08 = "E08"
    E09 = "E09"


@dataclass(frozen=True)
class Issue:
    file: Path
    line: int
    sample_id: str | None
    code: Code
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line} {self.sample_id or '-'} {self.code.value} {self.message}"


Finding = tuple[Code, str]


def panel_of(sample: Sample, target: PointTarget | BoxTarget):
    r = sample.render
    if r is None or target.panel is None or not 0 <= target.panel < len(r.panels):
        return None
    return r.panels[target.panel]


def check_image(sample: Sample, base: Path) -> Iterator[Finding]:
    img = sample.image
    path = base / img.path
    if not path.is_file():
        yield Code.E02, f"image missing: {img.path}"
        return
    try:
        with Image.open(path) as im:
            size = im.size
    except OSError as e:
        yield Code.E02, f"image unreadable: {e}"
        return
    if size != (img.width_px, img.height_px):
        yield Code.E02, f"image is {size[0]}x{size[1]}, declared {img.width_px}x{img.height_px}"
    if hashlib.sha256(path.read_bytes()).hexdigest() != img.sha256:
        yield Code.E02, "sha256 differs from file"


def check_geometry(sample: Sample, base: Path) -> Iterator[Finding]:
    w, h = sample.image.width_px, sample.image.height_px
    r = sample.render
    for i, t in enumerate(sample.targets):
        name = f"target {i}"
        if t.kind == "point":
            x, y = t.xy_px
            if not (0 <= x <= w and 0 <= y <= h):
                yield Code.E03, f"{name}: point outside image"
        else:
            x1, y1, x2, y2 = t.box_px
            if not (0 <= x1 and x2 <= w and 0 <= y1 and y2 <= h):
                yield Code.E03, f"{name}: box outside image"
            if x1 >= x2 or y1 >= y2:
                yield Code.E03, f"{name}: box has non-positive size"
        if r is None:
            yield Code.E03, f"{name}: targets need a render, and render is null"
            continue
        if t.panel is None or not 0 <= t.panel < len(r.panels):
            yield Code.E03, f"{name}: panel {t.panel} not in render"
            continue
        p = r.panels[t.panel]
        if t.lead != p.lead:
            yield Code.E03, f"{name}: lead {t.lead} but panel {t.panel} is {p.lead}"
        ref = t.signal_ref
        if ref is None:
            continue
        times = [ref.t_s] if t.kind == "point" else [ref.t_start_s, ref.t_end_s]
        if any(not p.t_start_s <= v <= p.t_end_s for v in times):
            yield Code.E03, f"{name}: time outside panel window"


def check_answer_coords(sample: Sample, base: Path) -> Iterator[Finding]:
    found = extract_coords(sample.answer.text)
    w, h = sample.image.width_px, sample.image.height_px
    expected = [(t.kind, target_to_model_coords(t, w, h)) for t in sample.targets]
    if [k for k, _ in found] != [k for k, _ in expected]:
        yield Code.E04, (
            f"answer text has {len(found)} coordinate groups, "
            f"targets give {len(expected)}, or their kinds or order differ"
        )
        return
    for i, ((_, got), (_, want)) in enumerate(zip(found, expected)):
        if len(got) != len(want) or any(abs(a - b) > CODEC_TOL_UNITS for a, b in zip(got, want)):
            yield Code.E04, f"answer coords {i} are {got}, codec gives {want}"


def check_mapping(sample: Sample, base: Path) -> Iterator[Finding]:
    r = sample.render
    for i, t in enumerate(sample.targets):
        if r is None or t.signal_ref is None or panel_of(sample, t) is None:
            continue
        if t.kind == "point":
            ex, ey = signal_to_pixel(r, t.panel, t.signal_ref.t_s, t.signal_ref.mv)
            err = ((ex - t.xy_px[0]) ** 2 + (ey - t.xy_px[1]) ** 2) ** 0.5
            if err > MAPPING_TOL_PX:
                yield Code.E05, f"target {i}: xy_px is {err:.2f} px from signal_ref mapping"
        else:
            want = signal_box_to_pixel_box(r, t.panel, t.signal_ref)
            err = max(abs(a - b) for a, b in zip(want, t.box_px))
            if err > MAPPING_TOL_PX:
                yield Code.E05, f"target {i}: box_px edge is {err:.2f} px from signal_ref mapping"


def check_task(sample: Sample, base: Path) -> Iterator[Finding]:
    spec = TASKS[sample.task]
    a = sample.answer
    if a.type != spec.answer_type:
        yield Code.E06, f"{sample.task.value} needs answer type {spec.answer_type.value}, got {a.type.value}"
    if a.unit not in spec.units:
        yield Code.E06, f"{sample.task.value} needs unit in {[u and u.value for u in spec.units]}, got {a.unit and a.unit.value}"
    if spec.requires_measure and a.measure is None:
        yield Code.E06, f"{sample.task.value} needs answer.measure"
    if not spec.requires_measure and a.measure is not None:
        yield Code.E06, f"{sample.task.value} must have answer.measure null, got {a.measure.value}"
    if a.measure is not None and MEASURES[a.measure].unit is not a.unit:
        unit = a.unit.value if a.unit else None
        yield Code.E06, f"measure {a.measure.value} is in {MEASURES[a.measure].unit.value}, answer unit is {unit}"
    if not VALUE_CHECKS[a.type](a.value):
        yield Code.E06, f"value {a.value!r} is not valid for answer type {a.type.value}"
    kinds = tuple(t.kind for t in sample.targets)
    if kinds != spec.targets:
        yield Code.E06, f"{sample.task.value} needs targets {list(spec.targets)}, got {list(kinds)}"


def check_split(sample: Sample, base: Path) -> Iterator[Finding]:
    s = sample.source
    if s.dataset is Dataset.ptbxl:
        if s.strat_fold is None:
            yield Code.E07, "ptbxl sample needs strat_fold"
            return
        want = ptbxl_split(s.strat_fold)
        if s.split is not want:
            yield Code.E07, f"strat_fold {s.strat_fold} is {want.value}, sample says {s.split.value}"
    else:
        if s.split is not Split.test:
            yield Code.E07, f"{s.dataset.value} samples must be test, got {s.split.value}"
        if s.strat_fold is not None:
            yield Code.E07, f"{s.dataset.value} samples must not carry strat_fold"


def check_reasoning(sample: Sample, base: Path) -> Iterator[Finding]:
    a = sample.answer
    if sample.reasoning is None or isinstance(a.value, (str, list)) or a.value is None:
        return
    tol = REASONING_TOL.get(a.unit, DEFAULT_REASONING_TOL)
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", sample.reasoning.text)]
    if not any(abs(n - a.value) <= tol for n in numbers):
        yield Code.E08, f"answer value {a.value} not found in reasoning within {tol}"


SAMPLE_CHECKS = (
    check_image,
    check_geometry,
    check_answer_coords,
    check_mapping,
    check_task,
    check_split,
    check_reasoning,
)


def expand(paths: list[Path]) -> list[Path]:
    files = []
    for p in paths:
        files.extend(sorted(p.rglob("*.jsonl")) if p.is_dir() else [p])
    return files


def check_against_manifest(sample: Sample, manifest: Manifest) -> Iterator[Finding]:
    s = sample.source
    if s.dataset is not Dataset.ptbxl:
        return
    row = manifest.get(s.record_id)
    if row is None:
        yield Code.E07, f"record {s.record_id} is not in the split manifest"
        return
    if (s.patient_id, s.strat_fold, s.split) != (row.patient_id, row.strat_fold, row.split):
        yield Code.E07, (
            f"record {s.record_id} is patient {row.patient_id}, fold {row.strat_fold}, {row.split.value} "
            f"in the manifest; sample says {s.patient_id}, {s.strat_fold}, {s.split.value}"
        )
    if row.excluded and s.split is Split.train:
        yield Code.E07, f"record {s.record_id} is excluded from training ({row.exclusion_reason})"


def validate_paths(paths: list[Path], manifest: Manifest | None = None) -> list[Issue]:
    issues: list[Issue] = []
    seen_ids: dict[str, tuple[Path, int]] = {}
    groups: dict[str, list[tuple[Path, int, Sample]]] = defaultdict(list)

    for file in expand([Path(p) for p in paths]):
        for lineno, raw in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                sample = Sample.model_validate_json(raw)
            except ValidationError as e:
                first = e.errors()[0]
                loc = ".".join(str(x) for x in first["loc"])
                issues.append(Issue(file, lineno, _loose_id(raw), Code.E01, f"{loc}: {first['msg']}"))
                continue

            for check in SAMPLE_CHECKS:
                issues.extend(
                    Issue(file, lineno, sample.sample_id, code, msg)
                    for code, msg in check(sample, file.parent)
                )
            if manifest is not None:
                issues.extend(
                    Issue(file, lineno, sample.sample_id, code, msg)
                    for code, msg in check_against_manifest(sample, manifest)
                )

            if sample.sample_id in seen_ids:
                f0, l0 = seen_ids[sample.sample_id]
                issues.append(
                    Issue(file, lineno, sample.sample_id, Code.E09, f"duplicate sample_id, first at {f0}:{l0}")
                )
            else:
                seen_ids[sample.sample_id] = (file, lineno)
            if sample.group is not None:
                groups[sample.group.group_id].append((file, lineno, sample))
                if sample.group.role not in GROUP_ROLES[sample.group.kind]:
                    issues.append(
                        Issue(
                            file,
                            lineno,
                            sample.sample_id,
                            Code.E09,
                            f"role {sample.group.role!r} invalid for {sample.group.kind.value} group",
                        )
                    )

    for gid, members in groups.items():
        if len(members) < 2:
            file, lineno, s = members[0]
            issues.append(Issue(file, lineno, s.sample_id, Code.E09, f"group {gid} has only 1 member"))
    return issues


def _loose_id(raw: str) -> str | None:
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    sid = obj.get("sample_id") if isinstance(obj, dict) else None
    return sid if isinstance(sid, str) else None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.validate")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--manifest", type=Path, help="split manifest CSV; also checks PTB-XL samples against it")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    manifest = load_manifest(args.manifest) if args.manifest else None
    issues = validate_paths(args.paths, manifest)
    for i in issues:
        print(i)
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
