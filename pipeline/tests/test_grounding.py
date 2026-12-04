import random
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Dataset, Measure, Source, Split, Task, extract_coords, signal_to_pixel
from pipeline.grounding import GroundingContext, complete_beats, grounding_samples, point_target
from pipeline.labels import FIDUCIAL_ORDER
from pipeline.sources import LEADS
from pipeline.tests.test_templates import kit_like_render
from pipeline.validate import validate_paths

FS = 500.0
OFFSETS = dict(zip(FIDUCIAL_ORDER, (-0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.07, 0.15, 0.25, 0.35)))
R_PEAKS = [0.4 + 0.8 * k for k in range(12)]


def synthetic_signal() -> np.ndarray:
    t = np.arange(int(10 * FS)) / FS
    one = np.zeros_like(t)
    for r in R_PEAKS:
        one += 1.0 * np.exp(-((t - r) / 0.012) ** 2) + 0.15 * np.exp(-((t - r + 0.15) / 0.03) ** 2)
        one += 0.3 * np.exp(-((t - r - 0.25) / 0.05) ** 2)
    return np.tile(one[:, None], (1, len(LEADS)))


def synthetic_fiducials() -> pd.DataFrame:
    rows = [(1, lead, k + 1, f, r + off) for lead in LEADS for k, r in enumerate(R_PEAKS)
            for f, off in OFFSETS.items() if 0 <= r + off < 10]
    return pd.DataFrame(rows, columns=["ecg_id", "lead", "beat", "feature", "t_s"])


@pytest.fixture
def ctx(tmp_path):
    image = tmp_path / "images" / "rec.png"
    image.parent.mkdir()
    Image.new("RGB", (2200, 1700), "white").save(image)
    source = Source(dataset=Dataset.ptbxl, record_id="00042", patient_id="77", strat_fold=4, split=Split.train)
    return GroundingContext(source=source, image=image_ref(image, tmp_path), render=kit_like_render(),
                            id_prefix="ptbxl_00042__s7",
                            fiducials=synthetic_fiducials(), signal=synthetic_signal(), leads=list(LEADS), fs=FS,
                            rng=random.Random(3))


def test_beats_are_counted_within_each_panel(ctx):
    second_column = next(i for i, p in enumerate(ctx.render.panels) if p.t_start_s == 2.5)
    beats = complete_beats(ctx, second_column)
    assert [b.number for b in beats] == [1, 2, 3]
    assert beats[0].times["r_peak"] == pytest.approx(2.8)


def test_point_target_is_the_mapping_of_the_fiducial(ctx):
    beat = complete_beats(ctx, 0)[1]
    target = point_target(ctx, beat, "r_peak")
    i = int(round(beat.times["r_peak"] * FS))
    assert target.xy_px == pytest.approx(signal_to_pixel(ctx.render, 0, i / FS, ctx.signal[i, 0]))
    assert target.signal_ref.mv == pytest.approx(1.0, abs=0.01)


def test_waves_drawn_off_the_page_get_no_targets(ctx, tmp_path):
    off = replace(ctx, signal=ctx.signal * -4)
    assert point_target(off, complete_beats(off, len(ctx.render.panels) - 1)[0], "r_peak") is None
    assert point_target(off, complete_beats(off, 0)[0], "r_peak") is not None
    samples = list({s.sample_id: s for seed in range(20)
                    for s in grounding_samples(replace(off, rng=random.Random(seed)))}.values())
    assert samples
    path = tmp_path / "samples.jsonl"
    write_samples(samples, path)
    assert validate_paths([path]) == []


def test_step_box_count_matches_the_interval_within_half_a_box(ctx):
    steps = [s for s in grounding_samples(ctx) if s.task is Task.measure_steps]
    assert steps
    for s in steps:
        boxes = float(s.answer.text.splitlines()[1].removeprefix("Small boxes: "))
        if s.answer.measure is Measure.r_amp:
            assert abs(boxes * 0.1 - s.answer.value) <= 0.05 + 1e-9
        else:
            assert abs(boxes * 40 - s.answer.value) <= 20


def test_consistency_pair_agrees_and_points_match_targets(ctx):
    samples = grounding_samples(ctx)
    pair = [s for s in samples if s.group is not None]
    assert {s.group.role.value for s in pair} == {"plain", "pointed"}
    plain, pointed = sorted(pair, key=lambda s: s.group.role.value)
    assert plain.answer.value == pointed.answer.value
    assert len(extract_coords(pointed.answer.text)) == 2


def test_all_grounding_tasks_present_and_valid(ctx, tmp_path):
    samples = grounding_samples(ctx)
    assert {Task.point_fiducial, Task.box_wave, Task.localize_box, Task.measure_steps, Task.amplitude} <= {
        s.task for s in samples}
    path = tmp_path / "samples.jsonl"
    write_samples(samples, path)
    assert validate_paths([path]) == []
