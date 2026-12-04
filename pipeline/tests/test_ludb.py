import random

import pandas as pd
import pytest
from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Dataset, Source, Split, Task, signal_to_pixel
from pipeline.grounding import GroundingContext, point_target
from pipeline.ludb import WAVE_COLUMNS, ludb_samples, panel_beats, panel_is_annotated, waves_from_annotation
from pipeline.sources import LEADS
from pipeline.tests.test_grounding import FS, synthetic_signal
from pipeline.tests.test_templates import kit_like_render
from pipeline.validate import validate_paths

R_PEAKS = [0.4 + 0.8 * k for k in range(12)]


def annotation():
    samples, symbols = [], []
    for r in R_PEAKS[1:-1]:
        for onset, peak, offset, sym in ((r - 0.20, r - 0.15, r - 0.10, "p"), (r - 0.05, r, r + 0.05, "N"),
                                         (r + 0.15, r + 0.25, r + 0.35, "t")):
            samples += [round(onset * FS), round(peak * FS), round(offset * FS)]
            symbols += ["(", sym, ")"]
    return samples, symbols


def waves() -> pd.DataFrame:
    samples, symbols = annotation()
    return pd.DataFrame([w for lead in LEADS for w in waves_from_annotation(lead, samples, symbols, FS)],
                        columns=WAVE_COLUMNS)


@pytest.fixture
def ctx(tmp_path):
    image = tmp_path / "images" / "ludb.png"
    image.parent.mkdir()
    Image.new("RGB", (2200, 1700), "white").save(image)
    source = Source(dataset=Dataset.ludb, record_id="7", patient_id="7", strat_fold=None, split=Split.test)
    return GroundingContext(source=source, image=image_ref(image, tmp_path), render=kit_like_render(),
                            id_prefix="ludb_007__s7", signal=synthetic_signal(),
                            leads=list(LEADS), fs=FS, rng=random.Random(1))


def test_triplets_become_waves_in_seconds():
    w = waves()
    first = w[w["lead"] == "II"].iloc[0]
    assert (first["wave"], first["onset"], first["peak"], first["offset"]) == pytest.approx(("p", 1.0, 1.05, 1.1))


def test_only_fully_annotated_panels_are_used(ctx):
    col = {p.t_start_s: i for i, p in enumerate(ctx.render.panels) if p.lead in ("I", "aVR", "V1", "V4")}
    assert not panel_is_annotated(waves(), ctx.render, col[0.0])
    assert panel_is_annotated(waves(), ctx.render, col[2.5])


def test_beats_take_the_p_before_and_the_t_after_their_qrs(ctx):
    panel = next(i for i, p in enumerate(ctx.render.panels) if p.lead == "V1")
    beats = panel_beats(waves(), ctx.render, panel)
    assert [b.number for b in beats] == [1, 2, 3]
    assert beats[0].times["p_onset"] == pytest.approx(5.0) and beats[0].times["t_offset"] == pytest.approx(5.55)


def test_a_beat_with_any_wave_outside_the_panel_is_not_counted(ctx):
    panel = next(i for i, p in enumerate(ctx.render.panels) if p.lead == "V1")
    early = waves()
    early[["onset", "peak", "offset"]] -= 0.1
    beats = panel_beats(early, ctx.render, panel)
    assert [b.number for b in beats] == [1, 2]
    assert beats[0].times["qrs_peak"] == pytest.approx(5.9)


def test_annotation_maps_to_the_expected_pixels(ctx):
    panel = next(i for i, p in enumerate(ctx.render.panels) if p.lead == "V1")
    beat = panel_beats(waves(), ctx.render, panel)[1]
    target = point_target(ctx, beat, "qrs_onset")
    i = round(beat.times["qrs_onset"] * FS)
    assert target.xy_px == pytest.approx(signal_to_pixel(ctx.render, panel, i / FS, ctx.signal[i, LEADS.index("V1")]))


def test_ludb_samples_validate(ctx, tmp_path):
    samples = list(ludb_samples(ctx, waves()))
    assert {s.task for s in samples} == {Task.point_fiducial, Task.box_wave, Task.localize_box}
    assert all(s.source.split is Split.test for s in samples)
    path = tmp_path / "samples.jsonl"
    write_samples(samples, path)
    assert validate_paths([path]) == []
