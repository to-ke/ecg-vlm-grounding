import argparse
import csv
import random
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from PIL import Image, ImageDraw

from pipeline.build import SAMPLES, image_ref, load_measurements, ptbxl_source, write_samples
from pipeline.contract import (
    Answer,
    AnswerType,
    Group,
    GroupKind,
    ImageRef,
    Measure,
    Render,
    Role,
    Sample,
    Source,
    Split,
    Task,
    Unit,
)
from pipeline.labels import load_fiducials
from pipeline.render import Rendered, load_signal, ptbxl_stem, render_distorted, standard_lead, to_pixels
from pipeline.splits import MANIFEST, load_manifest
from pipeline.templates import AMPLITUDE_QUESTIONS, make_sample, rounded, value_text
from pipeline.validate import validate_paths

PR_SHIFT_S = 0.060
ST_RAISE_MV = 0.2
ST_RAMP_S = 0.020
MIN_TP_S = 0.040
P_CUT_OFF_S = 0.3
PR_LEAD = "II"
PRECORDIAL = ("V1", "V2", "V3", "V4", "V5", "V6")
CHANGED_MIN_DIFF = 40
REGION_MARGIN_PX = 8
INSIDE_FLOOR = 0.99


class EditKind(str, Enum):
    pr = "pr"
    st = "st"


@dataclass(frozen=True)
class Edit:
    kind: EditKind
    lead: str

    @property
    def name(self) -> str:
        if self.kind is EditKind.pr:
            return f"pr_plus_{PR_SHIFT_S * 1000:g}ms_{self.lead}"
        return f"st_plus_{ST_RAISE_MV:g}mV_{self.lead}"


@dataclass(frozen=True)
class Plan:
    ecg_id: int
    kind: EditKind
    question_lead: str
    original_value: float
    edited: Edit
    control: Edit
    edited_column: np.ndarray
    control_column: np.ndarray

    @property
    def measure(self) -> Measure:
        return Measure.pr if self.kind is EditKind.pr else Measure.st

    @property
    def shift(self) -> float:
        return PR_SHIFT_S * 1000 if self.kind is EditKind.pr else ST_RAISE_MV


def lead_beats(fiducials: pd.DataFrame, lead: str) -> list[dict[str, float]]:
    f = fiducials[fiducials["lead"] == lead]
    beats = [dict(zip(g["feature"], g["t_s"])) for _, g in f.groupby("beat")]
    return sorted((b for b in beats if "r_peak" in b), key=lambda b: b["r_peak"])


def resample_at(x: np.ndarray, t_old: np.ndarray, fs: float) -> np.ndarray:
    return np.interp(t_old * fs, np.arange(len(x)), x)


def lengthen_pr(x: np.ndarray, beats: list[dict[str, float]], fs: float, shift_s: float = PR_SHIFT_S) -> np.ndarray | None:
    out = x.copy()
    start = 0.0
    edited = 0
    for i, b in enumerate(beats):
        if "t_offset" not in b and i + 1 < len(beats):
            return None
        if not {"p_onset", "p_offset", "qrs_onset"} <= b.keys():
            if i == 0 and b.get("qrs_onset", 0.0) < P_CUT_OFF_S:
                start = b.get("t_offset")
                continue
            return None
        new = [start, b["p_onset"] - shift_s, b["p_offset"] - shift_s, b["qrs_onset"]]
        old = [start, b["p_onset"], b["p_offset"], b["qrs_onset"]]
        if not (new[1] - new[0] >= MIN_TP_S and new[1] < new[2] < new[3] and old[2] < old[3]):
            return None
        idx = np.arange(int(np.ceil(start * fs)), int(np.floor(b["qrs_onset"] * fs)) + 1)
        out[idx] = resample_at(x, np.interp(idx / fs, new, old), fs)
        edited += 1
        start = b.get("t_offset")
    return out if edited else None


def ramp(t: np.ndarray, start: float, end: float) -> np.ndarray:
    u = np.clip((t - start) / (end - start), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def raise_st(x: np.ndarray, beats: list[dict[str, float]], fs: float, mv: float = ST_RAISE_MV) -> np.ndarray | None:
    t = np.arange(len(x)) / fs
    window = np.zeros_like(x)
    for b in beats:
        if not {"qrs_offset", "t_onset", "t_offset"} <= b.keys():
            return None
        j, t_on, t_off = b["qrs_offset"], b["t_onset"], b["t_offset"]
        if not (j < t_on < t_off):
            return None
        window = np.maximum(window, np.minimum(ramp(t, j - ST_RAMP_S, j), 1.0 - ramp(t, t_on, t_off)))
    return x + mv * window if beats else None


def lead_pr_ms(beats: list[dict[str, float]]) -> float | None:
    prs = [b["qrs_onset"] - b["p_onset"] for b in beats if {"p_onset", "qrs_onset"} <= b.keys()]
    return float(np.median(prs)) * 1000 if prs else None


def plan_groups(ecg_id: int, signal: np.ndarray, leads: list[str], fs: float, fiducials: pd.DataFrame,
                measurements: dict[tuple[Measure, str], float], rng: random.Random) -> list[Plan]:
    beats = {lead: lead_beats(fiducials, lead) for lead in leads}

    def edit(kind: EditKind, lead: str) -> np.ndarray | None:
        column = signal[:, leads.index(lead)]
        return lengthen_pr(column, beats[lead], fs) if kind is EditKind.pr else raise_st(column, beats[lead], fs)

    plans = []
    pr_edited = edit(EditKind.pr, PR_LEAD)
    pr = lead_pr_ms(beats[PR_LEAD])
    if pr_edited is not None and pr is not None:
        controls = [lead for lead in leads if lead != PR_LEAD and edit(EditKind.pr, lead) is not None]
        if controls:
            c = rng.choice(controls)
            plans.append(Plan(ecg_id, EditKind.pr, PR_LEAD, pr, Edit(EditKind.pr, PR_LEAD), Edit(EditKind.pr, c),
                              pr_edited, edit(EditKind.pr, c)))
    st_leads = [lead for lead in PRECORDIAL if (Measure.st, lead) in measurements and edit(EditKind.st, lead) is not None]
    if len(st_leads) >= 2:
        q, c = rng.sample(st_leads, 2)
        plans.append(Plan(ecg_id, EditKind.st, q, measurements[(Measure.st, q)], Edit(EditKind.st, q),
                          Edit(EditKind.st, c), edit(EditKind.st, q), edit(EditKind.st, c)))
    return plans


def write_edited(stem: Path, lead: str, column_mv: np.ndarray, out_dir: Path) -> Path:
    rec = wfdb.rdrecord(str(stem), physical=False)
    d = rec.d_signal.copy()
    j = [standard_lead(n) for n in rec.sig_name].index(lead)
    d[:, j] = np.round(column_mv * rec.adc_gain[j] + rec.baseline[j]).astype(d.dtype)
    out_dir.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(stem.name, fs=rec.fs, units=rec.units, sig_name=rec.sig_name, d_signal=d, fmt=rec.fmt,
                adc_gain=rec.adc_gain, baseline=rec.baseline, write_dir=str(out_dir))
    return out_dir / stem.name


@dataclass(frozen=True)
class Member:
    source: Source
    image: ImageRef
    render: Render
    id_prefix: str


def question(plan: Plan) -> tuple[str, str, Task, Unit]:
    if plan.kind is EditKind.pr:
        return "cf_interval_pr_lead_v1", f"What is the PR interval in lead {plan.question_lead}?", Task.interval, Unit.ms
    return "cf_amplitude_st_v1", AMPLITUDE_QUESTIONS[Measure.st].format(lead=plan.question_lead), Task.amplitude, Unit.mV


def group_samples(plan: Plan, members: dict[Role, Member]) -> list[Sample]:
    template_id, text, task, unit = question(plan)
    group_id = f"cf_{plan.ecg_id:05d}_{plan.kind.value}"
    values = {Role.original: plan.original_value, Role.edited: plan.original_value + plan.shift,
              Role.control: plan.original_value}
    edits = {Role.original: None, Role.edited: plan.edited.name, Role.control: plan.control.name}
    out = []
    for role, m in members.items():
        v = rounded(values[role], unit)
        out.append(make_sample(
            m, template_id, task, text,
            Answer(type=AnswerType(unit.value), value=v, unit=unit, measure=plan.measure, text=value_text(v, unit)),
            suffix=f"__{role.value}", group=Group(group_id=group_id, kind=GroupKind.counterfactual, role=role,
                                                  edit=edits[role])))
    return out


def changed_pixels(original: Path, edited: Path) -> np.ndarray:
    a = np.asarray(Image.open(original).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(edited).convert("RGB"), dtype=np.int16)
    return np.abs(a - b).max(axis=-1) > CHANGED_MIN_DIFF


def lead_boxes(render: Render, lead: str, columns: list[np.ndarray], fs: float) -> list[tuple[int, int, int, int]]:
    boxes = []
    for i, p in enumerate(render.panels):
        if p.lead != lead:
            continue
        idx = np.arange(round(p.t_start_s * fs), min(round(p.t_end_s * fs), len(columns[0])))
        xy = np.vstack([to_pixels(render, i, idx / fs, c[idx]) for c in columns])
        x0, y0 = np.maximum(np.floor(xy.min(axis=0)).astype(int) - REGION_MARGIN_PX, 0)
        x1, y1 = np.ceil(xy.max(axis=0)).astype(int) + REGION_MARGIN_PX
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    return boxes


def inside_share(changed: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> tuple[int, int]:
    region = np.zeros_like(changed)
    for x0, y0, x1, y1 in boxes:
        region[y0:y1 + 1, x0:x1 + 1] = True
    return int((changed & region).sum()), int(changed.sum())


def draw_diff(edited: Path, changed: np.ndarray, boxes: list[tuple[int, int, int, int]], out: Path) -> None:
    px = np.asarray(Image.open(edited).convert("RGB")).copy()
    px[changed] = (255, 0, 0)
    im = Image.fromarray(px)
    d = ImageDraw.Draw(im)
    for box in boxes:
        d.rectangle(box, outline=(0, 0, 255), width=2)
    im.save(out)


def pick_test_records(manifest, n: int, seed: int) -> list[int]:
    test = sorted(int(rid) for rid, row in manifest.items() if row.split is Split.test)
    return sorted(random.Random(seed).sample(test, min(n, len(test))))


def build_counterfactuals(ids: list[int], out_dir: Path, seed: int = 0, diffs: int = 6) -> tuple[Path, list[dict]]:
    manifest = load_manifest(MANIFEST)
    measurements = load_measurements()
    plans: list[Plan] = []
    signals = {}
    for ecg_id in ids:
        signal, leads, fs = load_signal(ecg_id)
        signals[ecg_id] = (signal, leads, fs)
        plans += plan_groups(ecg_id, signal, leads, fs, load_fiducials(ecg_id), measurements.get(ecg_id, {}),
                             random.Random(seed * 1_000_003 + ecg_id))
    images = out_dir / "images"
    record_ids = sorted({p.ecg_id for p in plans})
    seeds = {i: i for i in record_ids}
    work = Path(tempfile.mkdtemp(prefix="cf_"))
    renders: dict[tuple[EditKind, Role], dict[int, Rendered]] = {}
    try:
        for kind in EditKind:
            kind_plans = [p for p in plans if p.kind is kind]
            renders[(kind, Role.original)] = {r.ecg_id: r for r in render_distorted(
                [p.ecg_id for p in kind_plans], images, seeds, name_prefix=f"cf_{kind.value}_original_")}
            for role in (Role.edited, Role.control):
                stems = {}
                for p in kind_plans:
                    e, column = (p.edited, p.edited_column) if role is Role.edited else (p.control, p.control_column)
                    stems[p.ecg_id] = write_edited(ptbxl_stem(p.ecg_id), e.lead, column,
                                                   work / f"{kind.value}_{role.value}" / str(p.ecg_id))
                renders[(kind, role)] = {r.ecg_id: r for r in render_distorted(
                    list(stems), images, seeds, stems=stems, name_prefix=f"cf_{kind.value}_{role.value}_")}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    samples, report = [], []
    for p in plans:
        source = ptbxl_source(f"{p.ecg_id:05d}", manifest)
        rendered = {role: renders[(p.kind, role)][p.ecg_id] for role in (Role.original, Role.edited, Role.control)}
        members = {role: Member(source, image_ref(r.image, out_dir), r.render, f"ptbxl_{source.record_id}__s{r.render.seed}")
                   for role, r in rendered.items()}
        samples += group_samples(p, members)
        signal, leads, fs = signals[p.ecg_id]
        for role, e, column in ((Role.edited, p.edited, p.edited_column), (Role.control, p.control, p.control_column)):
            changed = changed_pixels(rendered[Role.original].image, rendered[role].image)
            boxes = lead_boxes(rendered[Role.original].render, e.lead, [signal[:, leads.index(e.lead)], column], fs)
            inside, total = inside_share(changed, boxes)
            report.append({"ecg_id": p.ecg_id, "kind": p.kind.value, "role": role.value, "edit": e.name,
                           "changed_px": total, "inside_px": inside})
            if len(report) <= diffs:
                (out_dir / "diffs").mkdir(exist_ok=True)
                draw_diff(rendered[role].image, changed, boxes, out_dir / "diffs" / f"{p.ecg_id:05d}_{e.name}.png")
    path = out_dir / "samples.jsonl"
    write_samples(samples, path)
    with open(out_dir / "pixel_diff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    return path, report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build counterfactual test pairs from PTB-XL test-fold records.")
    ap.add_argument("--records", type=int, default=100)
    ap.add_argument("--diffs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SAMPLES / "counterfactual_check")
    args = ap.parse_args()
    ids = pick_test_records(load_manifest(MANIFEST), args.records, args.seed)
    path, report = build_counterfactuals(ids, args.out, args.seed, args.diffs)
    rows = [Sample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    groups = Counter(r.group.group_id for r in rows)
    print(f"{len(rows)} samples in {len(groups)} groups from {len({r.source.record_id for r in rows})} records -> {path}")
    print("groups per kind:", dict(Counter(g.rsplit("_", 1)[1] for g in groups)))
    print("splits:", dict(Counter(r.source.split.value for r in rows)))
    print("validator issues:", len(validate_paths([path])))
    df = pd.DataFrame(report)
    total = df.groupby("role")[["inside_px", "changed_px"]].sum()
    print("changed pixels inside the edited lead's region:")
    print(total.assign(share=total.inside_px / total.changed_px).to_string())
    per_pair = df.assign(share=df.inside_px / df.changed_px.clip(lower=1))
    print("pairs below", INSIDE_FLOOR, ":", int((per_pair.share < INSIDE_FLOOR).sum()), "of", len(per_pair),
          "| pairs with no changed pixels:", int((df.changed_px == 0).sum()))


if __name__ == "__main__":
    main()
