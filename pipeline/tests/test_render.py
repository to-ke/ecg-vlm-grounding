from pathlib import Path

import numpy as np
import pytest
import wfdb
from PIL import Image, ImageDraw

from pipeline.contract import Panel, Render
from pipeline.render import KIT_DIR, KIT_PYTHON, IDENTITY, fit_panel, hits, render_records, to_pixels, trace_mask
from pipeline.sources import LEADS

FS = 500.0
SPIKES_S = (0.5, 1.2, 3.1, 6.4, 8.8)


def spike_signal(n: int = 5000) -> np.ndarray:
    sig = np.zeros(n)
    for t in SPIKES_S:
        i = int(t * FS)
        sig[i - 5:i + 6] = 1 - np.abs(np.arange(-5, 6)) / 5
    return sig


def test_fit_recovers_a_known_mapping():
    sig = spike_signal()
    start, end = 1250, 2500
    t = (start + np.arange(end - start)) / FS
    plotted = np.stack([700 - 78.74 * sig[start:end], 118.11 + (t - 2.5) * 196.85], axis=1)
    panel, err = fit_panel("V1", start, end, plotted, sig, FS)
    assert err < 1e-6
    assert panel.x0_px == pytest.approx(118.11)
    assert panel.px_per_s == pytest.approx(196.85)
    assert panel.px_per_mv == pytest.approx(78.74)
    assert panel.baseline_y_px == pytest.approx(700)


def test_mapped_spikes_land_on_drawn_trace_and_shifted_ones_miss():
    sig = spike_signal()
    panel = Panel(lead="II", t_start_s=0, t_end_s=10, x0_px=50, px_per_s=196.85, baseline_y_px=300, px_per_mv=78.74)
    render = Render(renderer="test", renderer_version="0", seed=0, paper_speed_mm_s=25, gain_mm_per_mv=10,
                    panels=[panel], homography=IDENTITY)
    t = np.arange(len(sig)) / FS
    line = to_pixels(render, 0, t, sig)
    im = Image.new("RGB", (2100, 400), "white")
    ImageDraw.Draw(im).line([tuple(p) for p in line], fill=(40, 40, 40), width=2)
    mask = trace_mask(np.asarray(im))
    tips = to_pixels(render, 0, np.array(SPIKES_S), np.ones(len(SPIKES_S)))
    assert hits(mask, tips).all()
    assert not hits(mask, tips + [0, -5]).any()


kit_available = Path(KIT_PYTHON).exists() and KIT_DIR.exists()


@pytest.mark.skipif(not kit_available, reason="ECG-Image-Kit environment not installed")
def test_kit_render_puts_known_spikes_on_dark_pixels(tmp_path):
    ecg_id = 99999
    rec_dir = tmp_path / "records500" / f"{ecg_id // 1000 * 1000:05d}"
    rec_dir.mkdir(parents=True)
    sig = np.tile(spike_signal()[:, None], (1, len(LEADS)))
    wfdb.wrsamp(f"{ecg_id:05d}_hr", fs=FS, units=["mV"] * len(LEADS), sig_name=list(LEADS), p_signal=sig,
                fmt=["16"] * len(LEADS), adc_gain=[1000.0] * len(LEADS), baseline=[0] * len(LEADS),
                write_dir=str(rec_dir))
    (r,) = render_records([ecg_id], tmp_path / "out", {ecg_id: 1}, root=tmp_path)
    assert r.max_fit_error_px < 0.01
    mask = trace_mask(np.asarray(Image.open(r.image).convert("RGB")))
    on, off = [], []
    for i, p in enumerate(r.render.panels):
        ts = np.array([s for s in SPIKES_S if p.t_start_s <= s < p.t_end_s])
        if len(ts):
            on.append(hits(mask, to_pixels(r.render, i, ts, np.ones(len(ts)))))
            off.append(hits(mask, to_pixels(r.render, i, ts + 0.1, np.full(len(ts), 0.5))))
    assert np.concatenate(on).all()
    assert not np.concatenate(off).any()
