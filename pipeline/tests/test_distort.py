import numpy as np
import pytest
from PIL import Image, ImageDraw

from pipeline.render import apply_homography, homography_from_points, random_homography, warp

W, H = 2200, 1700


@pytest.mark.parametrize("seed", range(5))
def test_known_homography_round_trips_a_point(seed):
    h = random_homography(W, H, np.random.default_rng(seed))
    pts = np.random.default_rng(seed + 100).uniform([0, 0], [W, H], size=(50, 2))
    back = apply_homography(np.linalg.inv(h), apply_homography(h, pts))
    assert np.abs(back - pts).max() < 0.1


def test_homography_from_points_maps_the_corners():
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    dst = src + [[10, 5], [-20, 8], [-3, -12], [7, -4]]
    assert apply_homography(homography_from_points(src, dst), src) == pytest.approx(dst)


@pytest.mark.parametrize("seed", range(3))
def test_random_homography_keeps_the_page_in_view(seed):
    h = random_homography(W, H, np.random.default_rng(seed))
    corners = apply_homography(h, np.array([[0, 0], [W, 0], [W, H], [0, H]], float))
    assert (corners >= 0).all() and (corners[:, 0] <= W).all() and (corners[:, 1] <= H).all()


def test_warped_dot_lands_where_the_homography_says():
    im = Image.new("RGB", (W, H), "white")
    x, y = 612.3, 488.7
    ImageDraw.Draw(im).ellipse((x - 6, y - 6, x + 6, y + 6), fill="black")
    h = random_homography(W, H, np.random.default_rng(7))
    out = np.asarray(warp(im, h, fill=(255, 255, 255)).convert("L"), float)
    weight = 255 - out
    ys, xs = np.mgrid[0:H, 0:W]
    centroid = np.array([(weight * (xs + 0.5)).sum(), (weight * (ys + 0.5)).sum()]) / weight.sum()
    assert centroid == pytest.approx(apply_homography(h, np.array([[x, y]]))[0], abs=0.5)
