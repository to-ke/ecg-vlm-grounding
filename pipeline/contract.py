import json
import re
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = 2
MODEL_GRID = 1000

Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
Quad = Annotated[list[float], Field(min_length=4, max_length=4)]
Row3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Matrix3 = Annotated[list[Row3], Field(min_length=3, max_length=3)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Dataset(str, Enum):
    ptbxl = "ptbxl"
    ludb = "ludb"
    ecg_image_db = "ecg_image_db"


class Split(str, Enum):
    train = "train"
    val = "val"
    test = "test"


TRAIN_FOLDS = range(1, 9)
VAL_FOLD = 9


def ptbxl_split(strat_fold: int) -> Split:
    if strat_fold in TRAIN_FOLDS:
        return Split.train
    return Split.val if strat_fold == VAL_FOLD else Split.test

class Wording(str, Enum):
    template = "template"
    gemini_rephrase = "gemini_rephrase"


class Task(str, Enum):
    layout = "layout"
    count = "count"
    rate = "rate"
    interval = "interval"
    amplitude = "amplitude"
    comparison = "comparison"
    localize_box = "localize_box"
    point_fiducial = "point_fiducial"
    box_wave = "box_wave"
    measure_steps = "measure_steps"
    diagnosis = "diagnosis"


class AnswerType(str, Enum):
    label = "label"
    integer = "integer"
    bpm = "bpm"
    ms = "ms"
    mV = "mV"
    yes_no = "yes_no"
    label_set = "label_set"
    box = "box"
    point = "point"
    steps = "steps"


class Unit(str, Enum):
    ms = "ms"
    mV = "mV"
    bpm = "bpm"


class Measure(str, Enum):
    """What a numeric answer measures. Its row in MEASURES gives the unit and clinical cutoffs."""

    rr = "rr"
    pr = "pr"
    qrs = "qrs"
    qt = "qt"
    qtc = "qtc"
    p_amp = "p_amp"
    r_amp = "r_amp"
    s_amp = "s_amp"
    t_amp = "t_amp"
    st = "st"


@dataclass(frozen=True)
class MeasureSpec:
    unit: Unit
    cutoffs: tuple[float, ...]


MEASURES: dict[Measure, MeasureSpec] = {
    Measure.rr: MeasureSpec(Unit.ms, ()),
    Measure.pr: MeasureSpec(Unit.ms, (120, 200)),
    Measure.qrs: MeasureSpec(Unit.ms, (120,)),
    Measure.qt: MeasureSpec(Unit.ms, ()),
    Measure.qtc: MeasureSpec(Unit.ms, (450, 460, 500)),
    Measure.p_amp: MeasureSpec(Unit.mV, ()),
    Measure.r_amp: MeasureSpec(Unit.mV, ()),
    Measure.s_amp: MeasureSpec(Unit.mV, ()),
    Measure.t_amp: MeasureSpec(Unit.mV, ()),
    Measure.st: MeasureSpec(Unit.mV, (0.1,)),
}


class GroupKind(str, Enum):
    counterfactual = "counterfactual"
    consistency = "consistency"


class Role(str, Enum):
    original = "original"
    edited = "edited"
    control = "control"
    plain = "plain"
    pointed = "pointed"


GROUP_ROLES = {
    GroupKind.counterfactual: frozenset({Role.original, Role.edited, Role.control}),
    GroupKind.consistency: frozenset({Role.plain, Role.pointed}),
}


class ImageRef(Strict):
    path: str
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Source(Strict):
    dataset: Dataset
    record_id: str
    patient_id: str
    strat_fold: int | None = Field(ge=1, le=10)
    split: Split


class Question(Strict):
    text: str
    template_id: str
    wording: Wording


class Answer(Strict):
    type: AnswerType
    value: str | int | float | list[str] | None
    unit: Unit | None
    measure: Measure | None
    text: str


class PointRef(Strict):
    t_s: float
    mv: float


class BoxRef(Strict):
    t_start_s: float
    t_end_s: float
    mv_min: float
    mv_max: float


class PointTarget(Strict):
    kind: Literal["point"]
    panel: int | None
    lead: str
    beat: int = Field(ge=1)
    feature: str
    xy_px: Pair
    signal_ref: PointRef | None = None


class BoxTarget(Strict):
    kind: Literal["box"]
    panel: int | None
    lead: str
    beat: int = Field(ge=1)
    feature: str
    box_px: Quad
    signal_ref: BoxRef | None = None


Target = Annotated[Union[PointTarget, BoxTarget], Field(discriminator="kind")]


class Reasoning(Strict):
    text: str
    origin: Literal["gemini"]


class Panel(Strict):
    lead: str
    t_start_s: float
    t_end_s: float
    x0_px: float
    px_per_s: float = Field(gt=0)
    baseline_y_px: float
    px_per_mv: float = Field(gt=0)


class Render(Strict):
    renderer: str
    renderer_version: str
    seed: int
    paper_speed_mm_s: float
    gain_mm_per_mv: float
    panels: list[Panel]
    homography: Matrix3


class Group(Strict):
    group_id: str
    kind: GroupKind
    role: Role
    edit: str | None = None


class Sample(Strict):
    sample_id: str
    contract_version: Literal[2]
    image: ImageRef
    source: Source
    task: Task
    question: Question
    answer: Answer
    targets: list[Target] = []
    reasoning: Reasoning | None = None
    render: Render | None
    group: Group | None = None
    tags: list[str] = []


@dataclass(frozen=True)
class TaskSpec:
    answer_type: AnswerType
    units: tuple[Unit | None, ...]
    targets: tuple[str, ...]
    requires_measure: bool = False


TASKS: dict[Task, TaskSpec] = {
    Task.layout: TaskSpec(AnswerType.label, (None,), ()),
    Task.count: TaskSpec(AnswerType.integer, (None,), ()),
    Task.rate: TaskSpec(AnswerType.bpm, (Unit.bpm,), ()),
    Task.interval: TaskSpec(AnswerType.ms, (Unit.ms,), (), requires_measure=True),
    Task.amplitude: TaskSpec(AnswerType.mV, (Unit.mV,), (), requires_measure=True),
    Task.comparison: TaskSpec(AnswerType.yes_no, (None,), ()),
    Task.diagnosis: TaskSpec(AnswerType.label_set, (None,), ()),
    Task.localize_box: TaskSpec(AnswerType.box, (None,), ("box",)),
    Task.point_fiducial: TaskSpec(AnswerType.point, (None,), ("point",)),
    Task.box_wave: TaskSpec(AnswerType.box, (None,), ("box",)),
    Task.measure_steps: TaskSpec(AnswerType.steps, (Unit.ms, Unit.mV), ("point", "point"), requires_measure=True),
}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


VALUE_CHECKS = {
    AnswerType.label: lambda v: isinstance(v, str),
    AnswerType.integer: lambda v: isinstance(v, int) and not isinstance(v, bool),
    AnswerType.bpm: _is_number,
    AnswerType.ms: _is_number,
    AnswerType.mV: _is_number,
    AnswerType.steps: _is_number,
    AnswerType.yes_no: lambda v: v in ("yes", "no"),
    AnswerType.label_set: lambda v: isinstance(v, list),
    AnswerType.box: lambda v: v is None,
    AnswerType.point: lambda v: v is None,
}


def signal_to_pixel(
    render: Render, panel_idx: int, t_s: float, mv: float
) -> tuple[float, float]:
    p = render.panels[panel_idx]
    cx = p.x0_px + (t_s - p.t_start_s) * p.px_per_s
    cy = p.baseline_y_px - mv * p.px_per_mv
    h = render.homography
    w = h[2][0] * cx + h[2][1] * cy + h[2][2]
    x = (h[0][0] * cx + h[0][1] * cy + h[0][2]) / w
    y = (h[1][0] * cx + h[1][1] * cy + h[1][2]) / w
    return x, y


def signal_box_to_pixel_box(render: Render, panel_idx: int, ref: BoxRef) -> list[float]:
    corners = [
        signal_to_pixel(render, panel_idx, t, mv)
        for t in (ref.t_start_s, ref.t_end_s)
        for mv in (ref.mv_min, ref.mv_max)
    ]
    xs, ys = zip(*corners)
    return [min(xs), min(ys), max(xs), max(ys)]


def to_model_x(x_px: float, width_px: int) -> int:
    return round(x_px / width_px * MODEL_GRID)


def to_model_y(y_px: float, height_px: int) -> int:
    return round(y_px / height_px * MODEL_GRID)


def target_to_model_coords(target: PointTarget | BoxTarget, w: int, h: int) -> list[int]:
    if target.kind == "point":
        x, y = target.xy_px
        return [to_model_x(x, w), to_model_y(y, h)]
    x1, y1, x2, y2 = target.box_px
    return [to_model_x(x1, w), to_model_y(y1, h), to_model_x(x2, w), to_model_y(y2, h)]


_COORD_RE = r'"(bbox_2d|point_2d)"\s*:\s*\[([^\]]*)\]'
_NUM_RE = r"-?\d+(?:\.\d+)?"


def extract_coords(text: str) -> list[tuple[str, list[float]]]:
    found = []
    for m in re.finditer(_COORD_RE, text):
        kind = "box" if m.group(1) == "bbox_2d" else "point"
        found.append((kind, [float(n) for n in re.findall(_NUM_RE, m.group(2))]))
    return found


def schema_json() -> str:
    return json.dumps(Sample.model_json_schema(), indent=2) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="\n")
    sys.stdout.write(schema_json())
