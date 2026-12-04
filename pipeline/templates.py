import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace

from pipeline.contract import (
    MEASURES,
    Answer,
    AnswerType,
    Group,
    ImageRef,
    Measure,
    Question,
    Render,
    Sample,
    Source,
    Task,
    Unit,
    Wording,
)

NEAR_CUTOFF = {Unit.ms: 20.0, Unit.mV: 0.05}
MIN_P_AMP_MV = 0.03
RHYTHM_STRIP_S = 10.0
GRID_COLUMNS = 4

INTERVAL_QUESTIONS = {
    Measure.rr: "What is the RR interval?",
    Measure.pr: "What is the PR interval?",
    Measure.qrs: "What is the QRS duration?",
    Measure.qt: "What is the QT interval?",
    Measure.qtc: "What is the QTc interval?",
}
AMPLITUDE_QUESTIONS = {
    Measure.p_amp: "What is the P-wave amplitude in lead {lead}?",
    Measure.r_amp: "What is the R-wave amplitude in lead {lead}?",
    Measure.s_amp: "What is the S-wave amplitude in lead {lead}?",
    Measure.t_amp: "What is the T-wave amplitude in lead {lead}?",
    Measure.st: "What is the ST level at the J point in lead {lead}?",
}
COMPARISON_QUESTIONS = {
    Measure.pr: "Is the PR interval at least {cutoff:g} ms?",
    Measure.qrs: "Is the QRS duration at least {cutoff:g} ms?",
    Measure.qtc: "Is the QTc interval at least {cutoff:g} ms?",
    Measure.st: "Is the ST level at the J point in lead {lead} at least {cutoff:g} mV?",
}


@dataclass(frozen=True)
class RecordContext:
    ecg_id: int
    source: Source
    image: ImageRef
    render: Render | None
    id_prefix: str
    measurements: dict[tuple[Measure, str], float]
    scp_codes: tuple[str, ...]
    qrs_count: int | None
    rng: random.Random = field(compare=False)


def rounded(value: float, unit: Unit) -> float | int:
    return round(value, 2) if unit is Unit.mV else int(round(value))


def value_text(value: float | int, unit: Unit) -> str:
    return f"{value:g} {unit.value}"


def near_cutoff(value: float, measure: Measure) -> bool:
    spec = MEASURES[measure]
    return any(abs(value - c) <= NEAR_CUTOFF[spec.unit] + 1e-9 for c in spec.cutoffs)


def make_sample(ctx, template_id: str, task: Task, text: str, answer: Answer, tags: list[str] | None = None,
                suffix: str = "", targets: list | None = None, group: Group | None = None) -> Sample:
    return Sample(
        sample_id=f"{ctx.id_prefix}__{template_id}{suffix}",
        contract_version=2,
        image=ctx.image,
        source=ctx.source,
        task=task,
        question=Question(text=text, template_id=template_id, wording=Wording.template),
        answer=answer,
        targets=targets or [],
        render=ctx.render,
        group=group,
        tags=tags or [],
    )


def grid_panels(render: Render) -> list[list[str]]:
    grid = [p for p in render.panels if p.t_end_s - p.t_start_s < RHYTHM_STRIP_S]
    rows = sorted({round(p.baseline_y_px) for p in grid})
    return [[p.lead for p in sorted((p for p in grid if round(p.baseline_y_px) == y), key=lambda p: p.x0_px)]
            for y in rows]


def layout(ctx: RecordContext) -> Iterator[Sample]:
    if ctx.render is None:
        return
    strip = [p for p in ctx.render.panels if p.t_end_s - p.t_start_s >= RHYTHM_STRIP_S]
    if strip:
        lead = strip[0].lead
        yield make_sample(ctx, "layout_strip_v1", Task.layout,
                          "Which lead is shown in the long strip at the bottom of the page?",
                          Answer(type=AnswerType.label, value=lead, unit=None, measure=None, text=lead))
    grid = grid_panels(ctx.render)
    r = ctx.rng.randrange(len(grid))
    c = ctx.rng.randrange(len(grid[r]))
    lead = grid[r][c]
    yield make_sample(ctx, "layout_cell_v1", Task.layout,
                      f"Which lead is in row {r + 1}, column {c + 1} of the grid above the long strip?",
                      Answer(type=AnswerType.label, value=lead, unit=None, measure=None, text=lead))


def count(ctx: RecordContext) -> Iterator[Sample]:
    if ctx.qrs_count is not None:
        yield make_sample(ctx, "count_qrs_strip_v1", Task.count,
                          "How many QRS complexes are in the lead II rhythm strip?",
                          Answer(type=AnswerType.integer, value=ctx.qrs_count, unit=None, measure=None,
                                 text=str(ctx.qrs_count)))


def rate(ctx: RecordContext) -> Iterator[Sample]:
    rr = ctx.measurements.get((Measure.rr, ""))
    if rr is not None:
        bpm = int(round(60000 / rr))
        yield make_sample(ctx, "rate_v1", Task.rate, "What is the heart rate?",
                          Answer(type=AnswerType.bpm, value=bpm, unit=Unit.bpm, measure=None, text=f"{bpm} bpm"))


def interval(ctx: RecordContext) -> Iterator[Sample]:
    for measure, question in INTERVAL_QUESTIONS.items():
        raw = ctx.measurements.get((measure, ""))
        if raw is None:
            continue
        v = rounded(raw, Unit.ms)
        yield make_sample(ctx, f"interval_{measure.value}_v1", Task.interval, question,
                          Answer(type=AnswerType.ms, value=v, unit=Unit.ms, measure=measure, text=value_text(v, Unit.ms)),
                          tags=["near_cutoff"] if near_cutoff(v, measure) else [])


def amplitude_candidates(ctx: RecordContext) -> list[tuple[Measure, str, float]]:
    return [
        (m, lead, v) for (m, lead), v in sorted(ctx.measurements.items(), key=lambda kv: (kv[0][0].value, kv[0][1]))
        if m in AMPLITUDE_QUESTIONS and lead and not (m is Measure.p_amp and abs(v) < MIN_P_AMP_MV)
    ]


def amplitude(ctx: RecordContext, per_record: int = 2) -> Iterator[Sample]:
    candidates = amplitude_candidates(ctx)
    for measure, lead, raw in ctx.rng.sample(candidates, min(per_record, len(candidates))):
        v = rounded(raw, Unit.mV)
        yield make_sample(ctx, f"amplitude_{measure.value}_v1", Task.amplitude,
                          AMPLITUDE_QUESTIONS[measure].format(lead=lead),
                          Answer(type=AnswerType.mV, value=v, unit=Unit.mV, measure=measure, text=value_text(v, Unit.mV)),
                          tags=["near_cutoff"] if near_cutoff(v, measure) else [], suffix=f"__{lead}")


def comparison(ctx: RecordContext) -> Iterator[Sample]:
    for measure, question in COMPARISON_QUESTIONS.items():
        unit = MEASURES[measure].unit
        if measure is Measure.st:
            leads = [lead for (m, lead) in ctx.measurements if m is measure and lead]
            if not leads:
                continue
            lead = ctx.rng.choice(sorted(leads))
        else:
            lead = ""
        raw = ctx.measurements.get((measure, lead))
        if raw is None:
            continue
        v = rounded(raw, unit)
        cutoff = min(MEASURES[measure].cutoffs, key=lambda c: abs(v - c))
        answer = "yes" if v >= cutoff else "no"
        yield make_sample(ctx, f"comparison_{measure.value}_v1", Task.comparison,
                          question.format(cutoff=cutoff, lead=lead),
                          Answer(type=AnswerType.yes_no, value=answer, unit=None, measure=None, text=answer),
                          tags=["near_cutoff"] if abs(v - cutoff) <= NEAR_CUTOFF[unit] + 1e-9 else [],
                          suffix=f"__{lead}" if lead else "")


def diagnosis(ctx: RecordContext) -> Iterator[Sample]:
    if ctx.scp_codes:
        codes = sorted(ctx.scp_codes)
        yield make_sample(ctx, "diagnosis_scp_v1", Task.diagnosis,
                          "Which diagnostic statements apply to this ECG?",
                          Answer(type=AnswerType.label_set, value=codes, unit=None, measure=None, text=", ".join(codes)))


PERCEPTION_TEMPLATES: tuple[Callable[[RecordContext], Iterator[Sample]], ...] = (
    layout, count, rate, interval, amplitude, comparison, diagnosis,
)


def perception_samples(ctx: RecordContext) -> list[Sample]:
    seed = ctx.rng.random()
    return [s for template in PERCEPTION_TEMPLATES
            for s in template(replace(ctx, rng=random.Random(f"{seed}:{template.__name__}")))]
