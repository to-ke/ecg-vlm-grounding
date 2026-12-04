import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pipeline.contract import (
    Answer,
    AnswerType,
    BoxRef,
    BoxTarget,
    Group,
    GroupKind,
    ImageRef,
    Measure,
    PointRef,
    PointTarget,
    Render,
    Role,
    Sample,
    Source,
    Task,
    Unit,
    signal_box_to_pixel_box,
    signal_to_pixel,
    target_to_model_coords,
)
from pipeline.labels import FIDUCIAL_ORDER
from pipeline.templates import RHYTHM_STRIP_S, make_sample

SMALL_BOX_S = 0.040
SMALL_BOX_MV = 0.1
MIN_BOX_PX = 1.0
MIN_R_AMP_MV = 0.2

FEATURE_NAMES = {
    "p_onset": "P-wave onset",
    "p_peak": "P-wave peak",
    "qrs_onset": "QRS onset",
    "r_peak": "R peak",
    "qrs_offset": "QRS offset",
    "t_peak": "T-wave peak",
    "t_offset": "T-wave offset",
}
WAVES = {"P wave": ("p_onset", "p_offset"), "QRS complex": ("qrs_onset", "qrs_offset"), "T wave": ("t_onset", "t_offset")}
STEP_MEASURES = {
    Measure.rr: ("RR interval", "r_peak", "r_peak"),
    Measure.pr: ("PR interval", "p_onset", "qrs_onset"),
    Measure.qrs: ("QRS duration", "qrs_onset", "qrs_offset"),
}
ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


@dataclass(frozen=True)
class GroundingContext:
    source: Source
    image: ImageRef
    render: Render
    id_prefix: str
    signal: np.ndarray
    leads: list[str]
    fs: float
    rng: random.Random = field(compare=False)
    fiducials: pd.DataFrame = field(default_factory=pd.DataFrame, compare=False)


@dataclass(frozen=True)
class Beat:
    panel: int
    number: int
    times: dict[str, float]


def panel_phrase(render: Render, panel: int) -> str:
    p = render.panels[panel]
    if p.t_end_s - p.t_start_s >= RHYTHM_STRIP_S:
        return f"the lead {p.lead} rhythm strip"
    return f"lead {p.lead}"


def complete_beats(ctx: GroundingContext, panel: int) -> list[Beat]:
    p = ctx.render.panels[panel]
    f = ctx.fiducials[ctx.fiducials["lead"] == p.lead]
    beats = []
    for _, g in f.groupby("beat"):
        times = dict(zip(g["feature"], g["t_s"]))
        if set(FIDUCIAL_ORDER) <= times.keys() and all(p.t_start_s <= t < p.t_end_s for t in times.values()):
            beats.append(times)
    beats.sort(key=lambda t: t["r_peak"])
    return [Beat(panel, i + 1, t) for i, t in enumerate(beats)]


def mv_at(ctx: GroundingContext, panel: int, t: float) -> tuple[float, float]:
    i = int(round(t * ctx.fs))
    return i / ctx.fs, float(ctx.signal[i, ctx.leads.index(ctx.render.panels[panel].lead)])


def on_page(image: ImageRef, x: float, y: float) -> bool:
    return 0 <= x <= image.width_px and 0 <= y <= image.height_px


def point_target(ctx: GroundingContext, beat: Beat, feature: str) -> PointTarget | None:
    t, mv = mv_at(ctx, beat.panel, beat.times[feature])
    x, y = signal_to_pixel(ctx.render, beat.panel, t, mv)
    if not on_page(ctx.image, x, y):
        return None
    return PointTarget(kind="point", panel=beat.panel, lead=ctx.render.panels[beat.panel].lead, beat=beat.number,
                       feature=feature, xy_px=[x, y], signal_ref=PointRef(t_s=t, mv=mv))


def box_target(ctx: GroundingContext, beat: Beat, wave: str) -> BoxTarget | None:
    onset, offset = WAVES[wave]
    lead_idx = ctx.leads.index(ctx.render.panels[beat.panel].lead)
    i0, i1 = int(round(beat.times[onset] * ctx.fs)), int(round(beat.times[offset] * ctx.fs))
    if i1 <= i0:
        return None
    span = ctx.signal[i0:i1 + 1, lead_idx]
    ref = BoxRef(t_start_s=i0 / ctx.fs, t_end_s=i1 / ctx.fs, mv_min=float(span.min()), mv_max=float(span.max()))
    box = signal_box_to_pixel_box(ctx.render, beat.panel, ref)
    if box[2] - box[0] < MIN_BOX_PX or box[3] - box[1] < MIN_BOX_PX:
        return None
    if not (on_page(ctx.image, box[0], box[1]) and on_page(ctx.image, box[2], box[3])):
        return None
    return BoxTarget(kind="box", panel=beat.panel, lead=ctx.render.panels[beat.panel].lead, beat=beat.number,
                     feature=onset.split("_")[0], box_px=box, signal_ref=ref)


def coords_text(ctx: GroundingContext, targets, labels: list[str]) -> str:
    key = {"point": "point_2d", "box": "bbox_2d"}
    return json.dumps([
        {key[t.kind]: target_to_model_coords(t, ctx.image.width_px, ctx.image.height_px), "label": label}
        for t, label in zip(targets, labels)
    ])


def grounding_answer(ctx: GroundingContext, answer_type: AnswerType, targets, labels) -> Answer:
    return Answer(type=answer_type, value=None, unit=None, measure=None, text=coords_text(ctx, targets, labels))


def all_beats(ctx: GroundingContext) -> list[Beat]:
    return [b for i in range(len(ctx.render.panels)) for b in complete_beats(ctx, i)]


def point_fiducial(ctx: GroundingContext, n: int = 2) -> Iterator[Sample]:
    beats = all_beats(ctx)
    for beat in ctx.rng.sample(beats, min(n, len(beats))):
        feature = ctx.rng.choice(sorted(FEATURE_NAMES))
        target = point_target(ctx, beat, feature)
        if target is None:
            continue
        label = f"{FEATURE_NAMES[feature]} of beat {beat.number}"
        yield make_sample(
            ctx, f"point_{feature}_v1", Task.point_fiducial,
            f"Mark the {FEATURE_NAMES[feature]} of beat {beat.number} in {panel_phrase(ctx.render, beat.panel)}.",
            grounding_answer(ctx, AnswerType.point, [target], [label]),
            suffix=f"__p{beat.panel}b{beat.number}", targets=[target])


def box_wave(ctx: GroundingContext, n: int = 2) -> Iterator[Sample]:
    beats = all_beats(ctx)
    for beat in ctx.rng.sample(beats, min(n, len(beats))):
        wave = ctx.rng.choice(sorted(WAVES))
        target = box_target(ctx, beat, wave)
        if target is None:
            continue
        label = f"{wave} of beat {beat.number}"
        yield make_sample(
            ctx, f"box_{target.feature}_v1", Task.box_wave,
            f"Draw a box around the {wave} of beat {beat.number} in {panel_phrase(ctx.render, beat.panel)}.",
            grounding_answer(ctx, AnswerType.box, [target], [label]),
            suffix=f"__p{beat.panel}b{beat.number}", targets=[target])


def localize_box(ctx: GroundingContext) -> Iterator[Sample]:
    firsts = [b for b in all_beats(ctx) if b.number == 1]
    if not firsts:
        return
    beat = ctx.rng.choice(firsts)
    wave = ctx.rng.choice(sorted(WAVES))
    target = box_target(ctx, beat, wave)
    if target is not None:
        yield make_sample(
            ctx, f"localize_{target.feature}_v1", Task.localize_box,
            f"Where is the first {wave} in {panel_phrase(ctx.render, beat.panel)}?",
            grounding_answer(ctx, AnswerType.box, [target], [f"{wave} of beat 1"]),
            suffix=f"__p{beat.panel}", targets=[target])


def steps_text(ctx: GroundingContext, targets, labels, boxes: float, name: str, value, unit: Unit) -> str:
    return f"{coords_text(ctx, targets, labels)}\nSmall boxes: {boxes:g}\n{name}: {value:g} {unit.value}"


def half_boxes(x: float) -> float:
    return round(x * 2) / 2


def interval_steps(ctx: GroundingContext, measure: Measure) -> tuple[list, list[str], float, int] | None:
    name, first, second = STEP_MEASURES[measure]
    if measure is Measure.rr:
        strip = [i for i, p in enumerate(ctx.render.panels) if p.t_end_s - p.t_start_s >= RHYTHM_STRIP_S]
        beats = complete_beats(ctx, strip[0]) if strip else []
        if len(beats) < 2:
            return None
        k = ctx.rng.randrange(len(beats) - 1)
        a, b = beats[k], beats[k + 1]
    else:
        beats = all_beats(ctx)
        if not beats:
            return None
        a = b = ctx.rng.choice(beats)
    targets = [point_target(ctx, a, first), point_target(ctx, b, second)]
    if None in targets:
        return None
    dt = targets[1].signal_ref.t_s - targets[0].signal_ref.t_s
    if dt <= 0:
        return None
    labels = [f"{FEATURE_NAMES[first]} of beat {a.number}", f"{FEATURE_NAMES[second]} of beat {b.number}"]
    return targets, labels, half_boxes(dt / SMALL_BOX_S), int(round(dt * 1000))


def measure_steps(ctx: GroundingContext) -> Iterator[Sample]:
    measure = ctx.rng.choice(sorted(STEP_MEASURES, key=lambda m: m.value))
    steps = interval_steps(ctx, measure)
    if steps is None:
        return
    targets, labels, boxes, ms = steps
    name = STEP_MEASURES[measure][0]
    where = panel_phrase(ctx.render, targets[0].panel)
    if measure is Measure.rr:
        question = (f"Measure the RR interval between beats {targets[0].beat} and {targets[1].beat} in {where}. "
                    "Mark the two R peaks, count the small boxes between them, then give the interval.")
    else:
        question = (f"Measure the {name} of beat {targets[0].beat} in {where}. Mark where it starts and ends, "
                    "count the small boxes between them, then give the value.")
    yield make_sample(
        ctx, f"steps_{measure.value}_v1", Task.measure_steps, question,
        Answer(type=AnswerType.steps, value=ms, unit=Unit.ms, measure=measure,
               text=steps_text(ctx, targets, labels, boxes, name, ms, Unit.ms)),
        suffix=f"__p{targets[0].panel}b{targets[0].beat}", targets=targets)


def consistency_pair(ctx: GroundingContext) -> Iterator[Sample]:
    candidates = []
    for beat in all_beats(ctx):
        if ctx.render.panels[beat.panel].t_end_s - ctx.render.panels[beat.panel].t_start_s >= RHYTHM_STRIP_S:
            continue
        base, peak = point_target(ctx, beat, "qrs_onset"), point_target(ctx, beat, "r_peak")
        if base is None or peak is None:
            continue
        amp = round(peak.signal_ref.mv - base.signal_ref.mv, 2)
        if amp >= MIN_R_AMP_MV:
            candidates.append((beat, base, peak, amp))
    if not candidates:
        return
    beat, base, peak, amp = ctx.rng.choice(candidates)
    where = panel_phrase(ctx.render, beat.panel)
    ordinal = ORDINALS.get(beat.number, f"number {beat.number}")
    gid = f"{ctx.id_prefix}__cons_r_amp__p{beat.panel}b{beat.number}"
    labels = [f"QRS onset of beat {beat.number}", f"R peak of beat {beat.number}"]
    plain = make_sample(
        ctx, "cons_r_amp_plain_v1", Task.amplitude,
        f"What is the R-wave amplitude of the {ordinal} beat in {where}, measured from the QRS onset?",
        Answer(type=AnswerType.mV, value=amp, unit=Unit.mV, measure=Measure.r_amp, text=f"{amp:g} mV"),
        suffix=f"__p{beat.panel}b{beat.number}", group=Group(group_id=gid, kind=GroupKind.consistency, role=Role.plain))
    pointed = make_sample(
        ctx, "cons_r_amp_pointed_v1", Task.measure_steps,
        f"Point to the QRS onset and the R peak of the {ordinal} beat in {where}, count the small boxes between "
        "their heights, then give the R-wave amplitude.",
        Answer(type=AnswerType.steps, value=amp, unit=Unit.mV, measure=Measure.r_amp,
               text=steps_text(ctx, [base, peak], labels, half_boxes(amp / SMALL_BOX_MV), "R-wave amplitude", amp, Unit.mV)),
        suffix=f"__p{beat.panel}b{beat.number}", targets=[base, peak],
        group=Group(group_id=gid, kind=GroupKind.consistency, role=Role.pointed))
    yield plain
    yield pointed


GROUNDING_TEMPLATES = (point_fiducial, box_wave, localize_box, measure_steps, consistency_pair)


def grounding_samples(ctx: GroundingContext) -> list[Sample]:
    return [s for template in GROUNDING_TEMPLATES for s in template(ctx)]
