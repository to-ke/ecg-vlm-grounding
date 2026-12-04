import random

import numpy as np
import pytest
import wfdb
from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Dataset, Measure, Role, Source, Split
from pipeline.counterfactual import (
    PR_SHIFT_S,
    ST_RAISE_MV,
    EditKind,
    Member,
    group_samples,
    inside_share,
    lead_beats,
    lead_boxes,
    lengthen_pr,
    plan_groups,
    raise_st,
    write_edited,
)
from pipeline.sources import LEADS
from pipeline.tests.test_grounding import FS, synthetic_fiducials, synthetic_signal
from pipeline.tests.test_templates import kit_like_render
from pipeline.validate import validate_paths

ST_MEASUREMENTS = {(Measure.st, "V2"): 0.06, (Measure.st, "V4"): 0.03}


def column_and_beats(lead: str = "II"):
    return synthetic_signal()[:, LEADS.index(lead)], lead_beats(synthetic_fiducials(), lead)


def index(t: float) -> int:
    return int(round(t * FS))


def test_pr_edit_moves_each_p_wave_earlier_by_the_edit_size():
    x, beats = column_and_beats()
    edited = lengthen_pr(x, beats, FS)
    for b in beats:
        lo, hi = index(b["p_onset"] - 0.1), index(b["qrs_onset"])
        assert (lo + np.argmax(edited[lo:hi])) / FS == pytest.approx(b["p_peak"] - PR_SHIFT_S, abs=1 / FS)
        qrs_to_t = slice(index(b["qrs_onset"]) + 1, index(b["t_offset"]))
        assert np.array_equal(edited[qrs_to_t], x[qrs_to_t])


def test_pr_edit_refuses_when_the_tp_segment_is_too_short():
    x, beats = column_and_beats()
    assert lengthen_pr(x, beats, FS, shift_s=0.3) is None


def test_st_edit_raises_the_j_point_by_the_edit_size_and_leaves_the_pr_segment():
    x, beats = column_and_beats("V2")
    edited = raise_st(x, beats, FS)
    for b in beats:
        assert edited[index(b["qrs_offset"])] - x[index(b["qrs_offset"])] == pytest.approx(ST_RAISE_MV)
        assert edited[index(b["qrs_onset"] - 0.02)] == x[index(b["qrs_onset"] - 0.02)]
        assert edited[index(b["t_offset"])] == pytest.approx(x[index(b["t_offset"])])


def test_written_record_changes_only_the_edited_lead(tmp_path):
    signal = synthetic_signal()
    names = [n.upper() if n.startswith("a") else n for n in LEADS]
    wfdb.wrsamp("00042_hr", fs=FS, units=["mV"] * 12, sig_name=names, p_signal=signal, fmt=["16"] * 12,
                adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=str(tmp_path))
    stem = tmp_path / "00042_hr"
    j = LEADS.index("V5")
    out = write_edited(stem, "V5", signal[:, j] + 0.2, tmp_path / "edited")
    before = wfdb.rdrecord(str(stem), physical=False).d_signal
    after = wfdb.rdrecord(str(out), physical=False).d_signal
    others = [i for i in range(12) if i != j]
    assert np.array_equal(before[:, others], after[:, others])
    assert np.allclose(after[:, j] - before[:, j], 200, atol=1)


def plans():
    return plan_groups(42, synthetic_signal(), list(LEADS), FS, synthetic_fiducials(), ST_MEASUREMENTS,
                       random.Random(0))


def test_plans_edit_the_asked_lead_and_control_another():
    by_kind = {p.kind: p for p in plans()}
    pr, st = by_kind[EditKind.pr], by_kind[EditKind.st]
    assert pr.edited.lead == "II" and pr.control.lead != "II"
    assert {st.edited.lead, st.control.lead} == {"V2", "V4"}
    assert st.original_value == ST_MEASUREMENTS[(Measure.st, st.question_lead)]
    assert pr.original_value == pytest.approx(150.0)


def test_group_answers_shift_by_the_edit_size_and_validate(tmp_path):
    source = Source(dataset=Dataset.ptbxl, record_id="00042", patient_id="77", strat_fold=10, split=Split.test)
    members = {}
    for role in Role.original, Role.edited, Role.control:
        image = tmp_path / "images" / f"{role.value}.png"
        image.parent.mkdir(exist_ok=True)
        Image.new("RGB", (2200, 1700), "white").save(image)
        members[role] = Member(source, image_ref(image, tmp_path), kit_like_render(), "ptbxl_00042__s42")
    samples = [s for p in plans() for s in group_samples(p, members)]
    for kind, shift in (("pr", PR_SHIFT_S * 1000), ("st", ST_RAISE_MV)):
        value = {s.group.role: s.answer.value for s in samples if s.group.group_id == f"cf_00042_{kind}"}
        assert value[Role.edited] - value[Role.original] == pytest.approx(shift)
        assert value[Role.control] == value[Role.original]
    path = tmp_path / "samples.jsonl"
    write_samples(samples, path)
    assert validate_paths([path]) == []


def test_changes_count_inside_only_within_the_edited_leads_panels():
    render = kit_like_render()
    x = synthetic_signal()[:, LEADS.index("V5")]
    boxes = lead_boxes(render, "V5", [x], FS)
    v5 = next(p for p in render.panels if p.lead == "V5")
    v1 = next(p for p in render.panels if p.lead == "V1")
    changed = np.zeros((1700, 2200), bool)
    for p in (v5, v1):
        changed[round(p.baseline_y_px), round(p.x0_px + 100)] = True
    assert inside_share(changed, boxes) == (1, 2)
