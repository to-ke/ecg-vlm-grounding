import random

import numpy as np
import pytest
from PIL import Image

from pipeline.build import image_ref, write_samples
from pipeline.contract import Dataset, Source, Split, extract_coords, signal_to_pixel
from pipeline.crops import crop_homography, crop_samples, move_target, panel_crop_box
from pipeline.grounding import GroundingContext, grounding_samples
from pipeline.render import random_homography
from pipeline.sources import LEADS
from pipeline.tests.test_grounding import FS, synthetic_fiducials, synthetic_signal
from pipeline.tests.test_templates import kit_like_render
from pipeline.validate import validate_paths


@pytest.fixture
def distorted(tmp_path):
    image = tmp_path / "images" / "rec.png"
    image.parent.mkdir()
    Image.new("RGB", (2200, 1700), "white").save(image)
    h = random_homography(2200, 1700, np.random.default_rng(5))
    source = Source(dataset=Dataset.ptbxl, record_id="00042", patient_id="77", strat_fold=4, split=Split.train)
    return GroundingContext(source=source, image=image_ref(image, tmp_path), id_prefix="ptbxl_00042__s7",
                            render=kit_like_render().model_copy(update={"homography": h.tolist()}),
                            signal=synthetic_signal(), leads=list(LEADS), fs=FS, rng=random.Random(3),
                            fiducials=synthetic_fiducials())


def test_target_maps_to_the_crop_and_back_unchanged(distorted):
    target = next(t for s in grounding_samples(distorted) for t in s.targets if t.kind == "point")
    box = panel_crop_box(distorted.render, target.panel, 2200, 1700)
    shift = crop_homography(box, 2)
    back = move_target(move_target(target, shift), np.linalg.inv(shift))
    assert back.xy_px == pytest.approx(target.xy_px, abs=1e-9)


def test_crop_targets_follow_the_signal_mapping(distorted):
    sample = next(s for s in grounding_samples(distorted) if s.targets and s.targets[0].kind == "point")
    t = sample.targets[0]
    box = panel_crop_box(distorted.render, t.panel, 2200, 1700)
    moved = move_target(t, crop_homography(box, 2))
    render = distorted.render.model_copy(
        update={"homography": (crop_homography(box, 2) @ np.asarray(distorted.render.homography)).tolist()})
    assert moved.xy_px == pytest.approx(signal_to_pixel(render, t.panel, t.signal_ref.t_s, t.signal_ref.mv))


def test_crop_samples_validate_and_carry_recomputed_coordinates(distorted, tmp_path):
    src = tmp_path / "src"
    page = src / "images" / "page.png"
    page.parent.mkdir(parents=True)
    Image.new("RGB", (2200, 1700), "white").save(page)
    ctx = GroundingContext(**{**distorted.__dict__, "image": image_ref(page, src), "rng": random.Random(3)})
    samples = [s for s in grounding_samples(ctx) if s.targets]
    crops = crop_samples(samples, src, tmp_path / "crops")
    assert crops and {t for c in crops for t in c.tags} >= {"variant:crop", "variant:crop_x2"}
    for c in crops:
        assert [k for k, _ in extract_coords(c.answer.text)] == [t.kind for t in c.targets]
        assert c.group is None
    path = tmp_path / "crops" / "samples.jsonl"
    write_samples(crops, path)
    assert validate_paths([path]) == []
    with Image.open(tmp_path / "crops" / crops[1].image.path) as im:
        assert im.size == (crops[1].image.width_px, crops[1].image.height_px)
