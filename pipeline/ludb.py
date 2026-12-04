import argparse
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import wfdb

from pipeline.build import SAMPLES, draw_targets, image_ref, write_samples
from pipeline.contract import AnswerType, Dataset, Render, Sample, Source, Split, Task
from pipeline.grounding import (
    FEATURE_NAMES,
    Beat,
    GroundingContext,
    box_target,
    grounding_answer,
    panel_phrase,
    point_target,
)
from pipeline.render import load_signal_at, render_records
from pipeline.sources import LEADS, LUDB
from pipeline.templates import make_sample
from pipeline.validate import validate_paths

SYMBOL_WAVE = {"p": "p", "N": "qrs", "t": "t"}
WAVE_NAME = {"p": "P wave", "qrs": "QRS complex", "t": "T wave"}
POINT_FEATURES = ("p_onset", "p_peak", "qrs_onset", "qrs_offset", "t_peak", "t_offset")
WAVE_COLUMNS = ["lead", "wave", "onset", "peak", "offset"]


def ludb_stem(record: int, root: Path = LUDB) -> Path:
    return root / "data" / str(record)


def waves_from_annotation(lead: str, samples, symbols, fs: float) -> list[tuple]:
    out = []
    for i in range(len(symbols) - 2):
        if symbols[i] == "(" and symbols[i + 1] in SYMBOL_WAVE and symbols[i + 2] == ")":
            out.append((lead, SYMBOL_WAVE[symbols[i + 1]], samples[i] / fs, samples[i + 1] / fs, samples[i + 2] / fs))
    return out


def load_waves(record: int, root: Path = LUDB) -> pd.DataFrame:
    rows = []
    for lead in LEADS:
        ann = wfdb.rdann(str(ludb_stem(record, root)), lead.lower())
        rows += waves_from_annotation(lead, ann.sample, ann.symbol, ann.fs)
    return pd.DataFrame(rows, columns=WAVE_COLUMNS)


def panel_is_annotated(waves: pd.DataFrame, render: Render, panel: int) -> bool:
    p = render.panels[panel]
    w = waves[waves["lead"] == p.lead]
    return not w.empty and w["onset"].min() <= p.t_start_s and w["offset"].max() >= p.t_end_s


def panel_beats(waves: pd.DataFrame, render: Render, panel: int) -> list[Beat]:
    p = render.panels[panel]
    w = waves[waves["lead"] == p.lead]
    qrs = w[w["wave"] == "qrs"].sort_values("onset").to_dict("records")
    beats = []
    for i, q in enumerate(qrs):
        times = {"qrs_onset": q["onset"], "qrs_peak": q["peak"], "qrs_offset": q["offset"]}
        before = qrs[i - 1]["offset"] if i else float("-inf")
        after = qrs[i + 1]["onset"] if i + 1 < len(qrs) else float("inf")
        pw = w[(w["wave"] == "p") & (w["onset"] >= before) & (w["offset"] <= q["onset"])]
        tw = w[(w["wave"] == "t") & (w["onset"] >= q["offset"]) & (w["offset"] <= after)]
        if len(pw):
            r = pw.sort_values("onset").iloc[-1]
            times |= {"p_onset": r["onset"], "p_peak": r["peak"], "p_offset": r["offset"]}
        if len(tw):
            r = tw.sort_values("onset").iloc[0]
            times |= {"t_onset": r["onset"], "t_peak": r["peak"], "t_offset": r["offset"]}
        if all(p.t_start_s <= t < p.t_end_s for t in times.values()):
            beats.append(Beat(panel, len(beats) + 1, times))
    return beats


def first_of_its_kind(waves: pd.DataFrame, render: Render, beat: Beat, wave: str) -> bool:
    p = render.panels[beat.panel]
    onset = beat.times[f"{wave}_onset"]
    w = waves[(waves["lead"] == p.lead) & (waves["wave"] == wave)]
    return not ((w["onset"] >= p.t_start_s) & (w["onset"] < onset)).any()


def ludb_samples(ctx: GroundingContext, waves: pd.DataFrame, n_points: int = 4, n_boxes: int = 4,
                 n_localize: int = 2) -> Iterator[Sample]:
    panels = [i for i in range(len(ctx.render.panels)) if panel_is_annotated(waves, ctx.render, i)]
    beats = [b for i in panels for b in panel_beats(waves, ctx.render, i)]
    points = [(b, f) for b in beats for f in POINT_FEATURES if f in b.times]
    for beat, feature in ctx.rng.sample(points, min(n_points, len(points))):
        target = point_target(ctx, beat, feature)
        if target is None:
            continue
        yield make_sample(
            ctx, f"point_{feature}_v1", Task.point_fiducial,
            f"Mark the {FEATURE_NAMES[feature]} of beat {beat.number} in {panel_phrase(ctx.render, beat.panel)}.",
            grounding_answer(ctx, AnswerType.point, [target], [f"{FEATURE_NAMES[feature]} of beat {beat.number}"]),
            suffix=f"__p{beat.panel}b{beat.number}", targets=[target])
    boxes = [(b, w) for b in beats for w in WAVE_NAME if f"{w}_onset" in b.times]
    for beat, wave in ctx.rng.sample(boxes, min(n_boxes, len(boxes))):
        target = box_target(ctx, beat, WAVE_NAME[wave])
        if target is None:
            continue
        yield make_sample(
            ctx, f"box_{wave}_v1", Task.box_wave,
            f"Draw a box around the {WAVE_NAME[wave]} of beat {beat.number} in {panel_phrase(ctx.render, beat.panel)}.",
            grounding_answer(ctx, AnswerType.box, [target], [f"{WAVE_NAME[wave]} of beat {beat.number}"]),
            suffix=f"__p{beat.panel}b{beat.number}", targets=[target])
    firsts = [(b, w) for b, w in boxes if first_of_its_kind(waves, ctx.render, b, w)]
    for beat, wave in ctx.rng.sample(firsts, min(n_localize, len(firsts))):
        target = box_target(ctx, beat, WAVE_NAME[wave])
        if target is None:
            continue
        yield make_sample(
            ctx, f"localize_{wave}_v1", Task.localize_box,
            f"Where is the first {WAVE_NAME[wave]} in {panel_phrase(ctx.render, beat.panel)}?",
            grounding_answer(ctx, AnswerType.box, [target], [f"{WAVE_NAME[wave]} of beat {beat.number}"]),
            suffix=f"__p{beat.panel}", targets=[target])


def build_ludb(records: list[int], out_dir: Path, seed: int = 0, root: Path = LUDB) -> Path:
    stems = {r: ludb_stem(r, root) for r in records}
    rendered = render_records(records, out_dir / "images", {r: r for r in records}, stems=stems, name_prefix="ludb_")
    samples = []
    for r in rendered:
        signal, leads, fs = load_signal_at(stems[r.ecg_id])
        source = Source(dataset=Dataset.ludb, record_id=str(r.ecg_id), patient_id=str(r.ecg_id), strat_fold=None,
                        split=Split.test)
        ctx = GroundingContext(source=source, image=image_ref(r.image, out_dir), render=r.render,
                               id_prefix=f"ludb_{r.ecg_id:03d}__s{r.render.seed}",
                               signal=signal, leads=leads, fs=fs, rng=random.Random(seed * 1_000_003 + r.ecg_id))
        samples += list(ludb_samples(ctx, load_waves(r.ecg_id, root)))
    path = out_dir / "samples.jsonl"
    write_samples(samples, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the LUDB pointing and box test set.")
    ap.add_argument("--records", type=int, default=200)
    ap.add_argument("--overlays", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SAMPLES / "ludb_check")
    args = ap.parse_args()
    path = build_ludb(list(range(1, args.records + 1)), args.out, args.seed)
    rows = [Sample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print(f"{len(rows)} samples from {len({r.source.record_id for r in rows})} records -> {path}")
    print("per task:", dict(Counter(r.task.value for r in rows)))
    print("splits:", dict(Counter(r.source.split.value for r in rows)))
    print("validator issues:", len(validate_paths([path])))
    overlay_dir = args.out / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    by_record: dict[str, Sample] = {}
    for r in rows:
        by_record.setdefault(r.source.record_id, r)
    for s in random.Random(args.seed).sample(sorted(by_record.values(), key=lambda s: s.sample_id),
                                             min(args.overlays, len(by_record))):
        draw_targets(s, args.out, overlay_dir / f"{s.sample_id}.png")


if __name__ == "__main__":
    main()
