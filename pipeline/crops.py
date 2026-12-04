import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.build import SAMPLES, draw_targets, image_ref, write_samples
from pipeline.contract import Answer, BoxTarget, PointTarget, Render, Sample, target_to_model_coords
from pipeline.render import apply_homography
from pipeline.validate import validate_paths

BAND_MV = 1.8
CROP_MARGIN_PX = 10
SCALES = {"crop": 1, "crop_x2": 2}


def panel_crop_box(render: Render, panel: int, width: int, height: int) -> tuple[int, int, int, int]:
    p = render.panels[panel]
    x1 = p.x0_px + (p.t_end_s - p.t_start_s) * p.px_per_s
    band = BAND_MV * p.px_per_mv
    corners = np.array([[x, y] for x in (p.x0_px, x1) for y in (p.baseline_y_px - band, p.baseline_y_px + band)])
    mapped = apply_homography(render.homography, corners)
    x0, y0 = np.maximum(np.floor(mapped.min(axis=0)).astype(int) - CROP_MARGIN_PX, 0)
    x1, y1 = np.ceil(mapped.max(axis=0)).astype(int) + CROP_MARGIN_PX
    return int(x0), int(y0), int(min(x1, width)), int(min(y1, height))


def crop_homography(box: tuple[int, int, int, int], scale: float) -> np.ndarray:
    return np.array([[scale, 0, -box[0] * scale], [0, scale, -box[1] * scale], [0, 0, 1]], float)


def move_target(t: PointTarget | BoxTarget, h: np.ndarray) -> PointTarget | BoxTarget:
    if t.kind == "point":
        (x, y), = apply_homography(h, np.array([t.xy_px]))
        return t.model_copy(update={"xy_px": [float(x), float(y)]})
    (x1, y1), (x2, y2) = apply_homography(h, np.array([t.box_px[:2], t.box_px[2:]]))
    return t.model_copy(update={"box_px": [float(x1), float(y1), float(x2), float(y2)]})


def recoord_text(text: str, targets, width: int, height: int) -> str:
    first, _, rest = text.partition("\n")
    entries = json.loads(first)
    for entry, t in zip(entries, targets):
        key = "point_2d" if t.kind == "point" else "bbox_2d"
        entry[key] = target_to_model_coords(t, width, height)
    return json.dumps(entries) + (f"\n{rest}" if rest else "")


def single_panel(sample: Sample) -> int | None:
    panels = {t.panel for t in sample.targets}
    return panels.pop() if len(panels) == 1 and sample.render is not None else None


def inside(t: PointTarget | BoxTarget, width: int, height: int) -> bool:
    xs, ys = (t.xy_px[::2], t.xy_px[1::2]) if t.kind == "point" else (t.box_px[::2], t.box_px[1::2])
    return all(0 <= x <= width for x in xs) and all(0 <= y <= height for y in ys)


def crop_sample(sample: Sample, src_dir: Path, out_dir: Path, variant: str) -> Sample | None:
    panel = single_panel(sample)
    if panel is None:
        return None
    scale = SCALES[variant]
    page = Image.open(src_dir / sample.image.path)
    box = panel_crop_box(sample.render, panel, page.width, page.height)
    shift = crop_homography(box, scale)
    width, height = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    targets = [move_target(t, shift) for t in sample.targets]
    if not all(inside(t, width, height) for t in targets):
        return None
    image = out_dir / "images" / f"{Path(sample.image.path).stem}__p{panel}_{variant}.png"
    if not image.exists():
        image.parent.mkdir(parents=True, exist_ok=True)
        page.convert("RGB").crop(box).resize((width, height), Image.Resampling.BICUBIC).save(image)
    render = sample.render.model_copy(update={"homography": (shift @ np.asarray(sample.render.homography)).tolist()})
    answer = Answer(**{**sample.answer.model_dump(), "text": recoord_text(sample.answer.text, targets, width, height)})
    return sample.model_copy(update={
        "sample_id": f"{sample.sample_id}__{variant}", "image": image_ref(image, out_dir), "targets": targets,
        "render": render, "answer": answer, "group": None, "reasoning": None,
        "tags": [*sample.tags, f"variant:{variant}"],
    })


def crop_samples(samples: list[Sample], src_dir: Path, out_dir: Path) -> list[Sample]:
    return [c for s in samples for v in SCALES if (c := crop_sample(s, src_dir, out_dir, v)) is not None]


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive per-lead crop variants from grounding samples.")
    ap.add_argument("samples", type=Path, help="samples.jsonl with grounding samples")
    ap.add_argument("--limit", type=int, default=500, help="source samples to crop")
    ap.add_argument("--overlays", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SAMPLES / "crops_check")
    args = ap.parse_args()
    rows = [Sample.model_validate_json(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line]
    picked = [s for s in rows if single_panel(s) is not None]
    picked = random.Random(args.seed).sample(picked, min(args.limit, len(picked)))
    crops = crop_samples(picked, args.samples.parent, args.out)
    path = args.out / "samples.jsonl"
    write_samples(crops, path)
    print(f"{len(crops)} crop samples from {len(picked)} source samples -> {path}")
    print("per task:", dict(Counter(c.task.value for c in crops)))
    print("per variant:", dict(Counter(t for c in crops for t in c.tags if t.startswith("variant:"))))
    issues = validate_paths([path])
    print("validator issues:", len(issues))
    for i in issues[:10]:
        print(i)
    overlay_dir = args.out / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    for s in random.Random(args.seed).sample(crops, min(args.overlays, len(crops))):
        draw_targets(s, args.out, overlay_dir / f"{s.sample_id}.png")


if __name__ == "__main__":
    main()
