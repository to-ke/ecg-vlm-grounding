import random
from collections import Counter

from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Dataset, Measure, Panel, Render, Source, Split, Task
from pipeline.render import IDENTITY
from pipeline.templates import RecordContext, grid_panels, perception_samples
from pipeline.validate import validate_paths

ROWS_TOP_DOWN = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def kit_like_render() -> Render:
    panels = []
    for row, leads in reversed(list(enumerate(ROWS_TOP_DOWN))):
        for col, lead in enumerate(leads):
            panels.append(Panel(lead=lead, t_start_s=2.5 * col, t_end_s=2.5 * (col + 1), x0_px=118 + 492 * col,
                                px_per_s=196.85, baseline_y_px=709 + 283 * row, px_per_mv=78.74))
    panels.append(Panel(lead="II", t_start_s=0, t_end_s=10, x0_px=118, px_per_s=196.85, baseline_y_px=1535,
                        px_per_mv=78.74))
    return Render(renderer="ecg-image-kit", renderer_version="test", seed=7, paper_speed_mm_s=25,
                  gain_mm_per_mv=10, panels=panels, homography=IDENTITY)


MEASUREMENTS = {
    (Measure.rr, ""): 812.4, (Measure.pr, ""): 196.6, (Measure.qrs, ""): 74.2, (Measure.qt, ""): 390.0,
    (Measure.qtc, ""): 432.7, (Measure.r_amp, "V5"): 1.234, (Measure.p_amp, "II"): 0.01,
    (Measure.st, "V2"): 0.06,
}


def context(tmp_path) -> RecordContext:
    image = tmp_path / "images" / "rec.png"
    image.parent.mkdir()
    Image.new("RGB", (2200, 1700), "white").save(image)
    source = Source(dataset=Dataset.ptbxl, record_id="00042", patient_id="77", strat_fold=4, split=Split.train)
    return RecordContext(ecg_id=42, source=source, image=image_ref(image, tmp_path), render=kit_like_render(),
                         id_prefix="ptbxl_00042__s7",
                         measurements=MEASUREMENTS, scp_codes=("SR", "NORM"), qrs_count=12, rng=random.Random(0))


def by_template(samples):
    return {s.question.template_id + (s.sample_id.split("__")[-1] if "__V" in s.sample_id else ""): s for s in samples}


def test_grid_rows_read_top_down():
    assert grid_panels(kit_like_render()) == ROWS_TOP_DOWN


def test_each_task_answers_with_the_label_value(tmp_path):
    samples = perception_samples(context(tmp_path))
    t = by_template(samples)
    assert t["layout_strip_v1"].answer.value == "II"
    cell = t["layout_cell_v1"]
    row, col = (int(x) for x in cell.question.text.split("row ")[1].split(" of")[0].split(", column "))
    assert cell.answer.value == ROWS_TOP_DOWN[row - 1][col - 1]
    assert t["count_qrs_strip_v1"].answer.value == 12
    assert t["rate_v1"].answer.text == "74 bpm"
    assert t["interval_pr_v1"].answer.value == 197 and t["interval_pr_v1"].tags == ["near_cutoff"]
    assert t["interval_qrs_v1"].answer.text == "74 ms" and t["interval_qrs_v1"].tags == []
    assert t["interval_qtc_v1"].answer.measure is Measure.qtc
    amps = [s for s in samples if s.task is Task.amplitude]
    assert {(s.answer.measure, s.answer.value) for s in amps} == {(Measure.r_amp, 1.23), (Measure.st, 0.06)}
    assert t["comparison_pr_v1"].question.text == "Is the PR interval at least 200 ms?"
    assert t["comparison_pr_v1"].answer.value == "no" and "near_cutoff" in t["comparison_pr_v1"].tags
    assert t["diagnosis_scp_v1"].answer.text == "NORM, SR"


def test_p_amplitude_without_a_p_wave_is_never_asked(tmp_path):
    samples = perception_samples(context(tmp_path))
    assert not any(s.answer.measure is Measure.p_amp for s in samples)


def test_every_task_is_present_and_every_sample_validates(tmp_path):
    samples = perception_samples(context(tmp_path))
    assert set(Counter(s.task for s in samples)) == {
        Task.layout, Task.count, Task.rate, Task.interval, Task.amplitude, Task.comparison, Task.diagnosis}
    path = tmp_path / "samples.jsonl"
    write_samples(samples, path)
    assert validate_paths([path]) == []
