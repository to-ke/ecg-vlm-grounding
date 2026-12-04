import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from PIL import Image, ImageDraw

from pipeline.contract import Panel, Render
from pipeline.labels import consistent_beats, load_fiducials
from pipeline.sources import DATA, LEADS, PTBXL, record_id

KIT_DIR = Path(os.environ.get(
    "ECG_IMAGE_KIT_DIR", DATA / "vendor" / "ecg-image-kit" / "codes" / "ecg-image-generator"))
KIT_PYTHON = os.environ.get("ECG_IMAGE_KIT_PYTHON", str(Path.home() / ".venvs" / "ecgkit" / "bin" / "python"))
KIT_COMMIT = "27b90f5"
DRIVER = Path(__file__).with_name("kit_driver.py")
RESOLUTION = 200
PAPER_SPEED_MM_S = 25.0
GAIN_MM_PER_MV = 10.0
CLEAN_FLAGS = ("--store_config", "2", "--lead_bbox", "--lead_name_bbox", "--pad_inches", "0", "-r", str(RESOLUTION))
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
NOISE = 10
EFFECT_FLAGS = ("--augment", "-rot", "0", "-noise", str(NOISE), "--deterministic_noise", "--wrinkles", "--hw_text",
                "--random_grid_color")
MAX_ROTATION_DEG = 4.0
MAX_CORNER_JITTER = 0.03
PAGE_MARGIN = 0.02
BACKDROP = (205, 200, 190)
DISTORTED_JPEG_QUALITY = 90
KIT_BATCH = 10
KIT_WORKERS = int(os.environ.get("ECG_KIT_WORKERS", "1"))
TRACE_MAX_CHANNEL = 128
HIT_RADIUS_PX = 1.5
FLAT_SIGNAL_MV = 1e-6


@dataclass(frozen=True)
class Rendered:
    ecg_id: int
    image: Path
    render: Render
    max_fit_error_px: float
    seconds: float


def standard_lead(name: str) -> str:
    return {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}.get(name.upper(), name.upper())


def ptbxl_stem(ecg_id: int, root: Path = PTBXL) -> Path:
    return root / "records500" / f"{ecg_id // 1000 * 1000:05d}" / f"{record_id(ecg_id)}_hr"


def load_signal(ecg_id: int, root: Path = PTBXL) -> tuple[np.ndarray, list[str], float]:
    return load_signal_at(ptbxl_stem(ecg_id, root))


def load_signal_at(stem: Path) -> tuple[np.ndarray, list[str], float]:
    rec = wfdb.rdrecord(str(stem))
    return rec.p_signal, [standard_lead(n) for n in rec.sig_name], float(rec.fs)


def fit_panel(lead: str, start: int, end: int, plotted: np.ndarray, signal: np.ndarray, fs: float) -> tuple[Panel, float]:
    t = (start + np.arange(end - start)) / fs
    v = signal[start:end]
    rows, cols = plotted[:, 0], plotted[:, 1]
    px_per_s, x_at_zero = np.polyfit(t, cols, 1)
    if np.ptp(v) > FLAT_SIGNAL_MV:
        slope, baseline = np.polyfit(v, rows, 1)
        px_per_mv = -slope
    else:
        px_per_mv = px_per_s * GAIN_MM_PER_MV / PAPER_SPEED_MM_S
        baseline = float(np.mean(rows + v * px_per_mv))
    error = max(np.abs(x_at_zero + px_per_s * t - cols).max(), np.abs(baseline - px_per_mv * v - rows).max())
    panel = Panel(
        lead=lead, t_start_s=start / fs, t_end_s=end / fs, x0_px=float(x_at_zero + px_per_s * start / fs),
        px_per_s=float(px_per_s), baseline_y_px=float(baseline), px_per_mv=float(px_per_mv),
    )
    return panel, float(error)


def render_from_kit_json(kit: dict, signal: np.ndarray, leads: list[str], fs: float, seed: int) -> tuple[Render, float]:
    fitted = [
        fit_panel(p["lead_name"], p["start_sample"], p["end_sample"], np.asarray(p["plotted_pixels"], float),
                  signal[:, leads.index(p["lead_name"])], fs)
        for p in kit["leads"]
    ]
    render = Render(
        renderer="ecg-image-kit", renderer_version=KIT_COMMIT, seed=seed,
        paper_speed_mm_s=PAPER_SPEED_MM_S, gain_mm_per_mv=GAIN_MM_PER_MV,
        panels=[p for p, _ in fitted], homography=IDENTITY,
    )
    return render, max(e for _, e in fitted)


def kit_workdir() -> Path:
    cwd = Path(tempfile.mkdtemp(prefix="ecgkit_cwd_"))
    for entry in KIT_DIR.iterdir():
        (cwd / entry.name).symlink_to(entry)
    return cwd


def run_kit(jobs: list[dict]) -> dict[str, float]:
    cwd = kit_workdir()
    jobs_file = cwd / "jobs.jsonl"
    jobs_file.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    try:
        proc = subprocess.run([KIT_PYTHON, str(DRIVER), str(jobs_file)], cwd=cwd, capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(KIT_DIR), "TF_CPP_MIN_LOG_LEVEL": "3",
                                   "MPLBACKEND": "Agg"})
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ECG-Image-Kit failed:\n{proc.stderr[-3000:]}")
    done = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{"id"')]
    return {d["id"]: d["seconds"] for d in done}


def render_records(ecg_ids, out_dir: Path, seeds: dict[int, int], flags=CLEAN_FLAGS, root: Path = PTBXL,
                   stems: dict[int, Path] | None = None, name_prefix: str = "",
                   batch_size: int = KIT_BATCH, workers: int = KIT_WORKERS) -> list[Rendered]:
    ecg_ids = list(ecg_ids)
    stems = stems or {i: ptbxl_stem(i, root) for i in ecg_ids}
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = [ecg_ids[start:start + batch_size] for start in range(0, len(ecg_ids), batch_size)]
    with ThreadPoolExecutor(workers) as pool:
        done = pool.map(lambda batch: _render_batch(batch, out_dir, seeds, flags, stems, name_prefix), batches)
        return [r for batch in done for r in batch]


def _render_batch(ecg_ids: list[int], out_dir: Path, seeds: dict[int, int], flags, stems: dict[int, Path],
                  name_prefix: str) -> list[Rendered]:
    work = Path(tempfile.mkdtemp(prefix="ecgkit_"))
    try:
        jobs = []
        for ecg_id in ecg_ids:
            job_dir = work / str(ecg_id)
            (job_dir / "out").mkdir(parents=True)
            src = stems[ecg_id]
            for ext in (".dat", ".hea"):
                shutil.copy(src.with_suffix(ext), job_dir / f"{src.name}{ext}")
            stem = job_dir / src.name
            jobs.append({"id": str(ecg_id), "dat": f"{stem}.dat", "hea": f"{stem}.hea",
                         "out_dir": str(job_dir / "out"), "seed": seeds[ecg_id], "flags": list(flags)})
        seconds = run_kit(jobs)
        results = []
        for ecg_id in ecg_ids:
            kit_out = work / str(ecg_id) / "out" / f"{stems[ecg_id].name}-0"
            kit = json.loads(kit_out.with_suffix(".json").read_text(encoding="utf-8"))
            signal, leads, fs = load_signal_at(stems[ecg_id])
            render, error = render_from_kit_json(kit, signal, leads, fs, seeds[ecg_id])
            image = out_dir / f"{name_prefix}{record_id(ecg_id)}_s{seeds[ecg_id]}.png"
            shutil.move(kit_out.with_suffix(".png"), image)
            results.append(Rendered(ecg_id, image, render, error, seconds[str(ecg_id)]))
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)


def homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    a = np.asarray(rows, float)
    h = np.linalg.solve(a[:, :8], a[:, 8])
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    pts = np.c_[xy, np.ones(len(xy))] @ np.asarray(h).T
    return pts[:, :2] / pts[:, 2:]


def random_homography(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    center = np.array([width / 2, height / 2])
    theta = np.deg2rad(rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    dst = (src - center) @ rot.T + center
    dst += rng.uniform(-MAX_CORNER_JITTER, MAX_CORNER_JITTER, size=(4, 2)) * [width, height]
    reach = np.abs(dst - center).max(axis=0)
    room = center * (1 - 2 * PAGE_MARGIN)
    dst = center + (dst - center) * min(1.0, *(room / reach))
    return homography_from_points(src, dst)


def warp(image: Image.Image, h: np.ndarray, fill=BACKDROP) -> Image.Image:
    inv = np.linalg.inv(h)
    inv = inv / inv[2, 2]
    return image.convert("RGB").transform(image.size, Image.Transform.PERSPECTIVE, tuple(inv.flatten()[:8]),
                                          resample=Image.Resampling.BICUBIC, fillcolor=fill)


def render_distorted(ecg_ids, out_dir: Path, seeds: dict[int, int], root: Path = PTBXL,
                     stems: dict[int, Path] | None = None, name_prefix: str = "") -> list[Rendered]:
    out = []
    for r in render_records(ecg_ids, out_dir, seeds, flags=CLEAN_FLAGS + EFFECT_FLAGS, root=root, stems=stems,
                            name_prefix=name_prefix):
        with Image.open(r.image) as im:
            h = random_homography(im.width, im.height, np.random.default_rng(r.render.seed))
            warped = warp(im, h)
        image = r.image.with_name(r.image.stem + "_d.jpg")
        warped.save(image, quality=DISTORTED_JPEG_QUALITY)
        r.image.unlink()
        render = r.render.model_copy(update={"homography": h.tolist()})
        out.append(Rendered(r.ecg_id, image, render, r.max_fit_error_px, r.seconds))
    return out


def to_pixels(render: Render, panel_idx: int, t_s: np.ndarray, mv: np.ndarray) -> np.ndarray:
    p = render.panels[panel_idx]
    pts = np.stack([p.x0_px + (t_s - p.t_start_s) * p.px_per_s, p.baseline_y_px - mv * p.px_per_mv, np.ones_like(t_s)])
    mapped = np.asarray(render.homography) @ pts
    return (mapped[:2] / mapped[2]).T


def trace_mask(image: np.ndarray) -> np.ndarray:
    return image[..., :3].max(axis=-1) < TRACE_MAX_CHANNEL


def hits(mask: np.ndarray, xy: np.ndarray, radius: float = HIT_RADIUS_PX) -> np.ndarray:
    h, w = mask.shape
    reach = int(np.ceil(radius))
    out = np.zeros(len(xy), bool)
    base = np.floor(xy).astype(int)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            px, py = base[:, 0] + dx, base[:, 1] + dy
            inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            near = np.hypot(px + 0.5 - xy[:, 0], py + 0.5 - xy[:, 1]) <= radius
            dark = np.zeros(len(xy), bool)
            dark[inside] = mask[py[inside], px[inside]]
            out |= inside & near & dark
    return out


def trace_hit_rate(image: np.ndarray, render: Render, signal: np.ndarray, leads: list[str], fs: float,
                   step: int = 10) -> tuple[int, int]:
    mask = trace_mask(image)
    hit = total = 0
    for i, p in enumerate(render.panels):
        idx = np.arange(round(p.t_start_s * fs), round(p.t_end_s * fs), step)
        xy = to_pixels(render, i, idx / fs, signal[idx, leads.index(p.lead)])
        h = hits(mask, xy)
        hit, total = hit + int(h.sum()), total + len(h)
    return hit, total


def draw_overlay(image_path: Path, points: list[tuple[float, float, str]], out: Path) -> None:
    im = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    colors = {"p_onset": (0, 160, 0), "qrs_onset": (0, 0, 255), "r_peak": (255, 0, 255),
              "qrs_offset": (0, 200, 255), "t_offset": (255, 140, 0)}
    for x, y, feature in points:
        c = colors.get(feature, (0, 0, 0))
        d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=c, width=2)
    im.save(out)


def fiducial_points(render: Render, fiducials: pd.DataFrame, signal: np.ndarray, leads: list[str], fs: float):
    points = []
    for i, p in enumerate(render.panels):
        f = fiducials[(fiducials["lead"] == p.lead) & (fiducials["t_s"] >= p.t_start_s) & (fiducials["t_s"] < p.t_end_s)]
        if f.empty:
            continue
        t = f["t_s"].to_numpy()
        mv = signal[np.round(t * fs).astype(int), leads.index(p.lead)]
        points += [(x, y, feat) for (x, y), feat in zip(to_pixels(render, i, t, mv), f["feature"])]
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description="Render PTB-XL records with ECG-Image-Kit and check the mapping.")
    ap.add_argument("--records", type=int, default=50)
    ap.add_argument("--first", type=int, default=1, help="first PTB-XL ecg_id to consider")
    ap.add_argument("--overlays", type=int, default=5)
    ap.add_argument("--out", type=Path, default=DATA / "renders" / "clean_check")
    ap.add_argument("--distort", action="store_true", help="add kit effects and a random homography")
    args = ap.parse_args()

    ids = [i for i in pd.read_csv(PTBXL / "ptbxl_database.csv", usecols=["ecg_id"])["ecg_id"] if i >= args.first][: args.records]
    start = time.perf_counter()
    render = render_distorted if args.distort else render_records
    rendered = render(ids, args.out, {i: i for i in ids})
    wall = time.perf_counter() - start
    hit = total = 0
    rows = []
    for r in rendered:
        signal, leads, fs = load_signal(r.ecg_id)
        image = np.asarray(Image.open(r.image).convert("RGB"))
        h, t = trace_hit_rate(image, r.render, signal, leads, fs)
        hit, total = hit + h, total + t
        rows.append({"ecg_id": r.ecg_id, "hit_rate": h / t, "max_fit_error_px": r.max_fit_error_px,
                     "px_per_s": r.render.panels[0].px_per_s, "px_per_mv": r.render.panels[0].px_per_mv})
        (args.out / f"{r.image.stem}.render.json").write_text(r.render.model_dump_json(indent=1), encoding="utf-8")
    for r in rendered[: args.overlays]:
        signal, leads, fs = load_signal(r.ecg_id)
        fid = load_fiducials(r.ecg_id)
        keep = consistent_beats(fid)
        fid = fid.set_index(["ecg_id", "lead", "beat"]).loc[keep].reset_index()
        draw_overlay(r.image, fiducial_points(r.render, fid, signal, leads, fs), args.out / f"{r.image.stem}.overlay.png")
    report = pd.DataFrame(rows)
    report.to_csv(args.out / "trace_hit.csv", index=False)
    print(report.describe().round(4).to_string())
    print(f"trace hit: {hit}/{total} = {hit / total:.4%} within {HIT_RADIUS_PX} px")
    print(f"render time: {wall:.1f} s wall for {len(ids)} records, kit per record median "
          f"{np.median([r.seconds for r in rendered]):.2f} s")


if __name__ == "__main__":
    main()
