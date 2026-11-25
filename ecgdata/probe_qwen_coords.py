"""Step 0 probe: which coordinate convention does a Qwen checkpoint emit for grounding.

Run on Colab with a GPU, never locally:
    python ecgdata/probe_qwen_coords.py --model <hf id> [--model <hf id> ...]

Needs torch, transformers and pillow. Standalone on purpose, so it runs without the repo on sys.path.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

PROMPT = (
    "Locate the red rectangle and the blue dot, output their bbox_2d and point_2d "
    "coordinates in JSON format."
)
SIZES = [(1600, 900), (900, 1400), (2200, 1700), (1280, 1280)]
OUT = Path("probe_qwen_coords_result.json")
HYPOTHESES = ("a_norm1000", "b_abs_original", "c_abs_resized")


def make_image(w: int, h: int):
    rect = (round(w * 0.55), round(h * 0.20), round(w * 0.85), round(h * 0.45))
    dot = (round(w * 0.25), round(h * 0.70))
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle(rect, fill=(220, 0, 0))
    r = max(8, min(w, h) // 40)
    d.ellipse((dot[0] - r, dot[1] - r, dot[0] + r, dot[1] + r), fill=(0, 0, 220))
    return im, rect, dot


def parse(text: str):
    """Return {"rect": (kind, nums), "dot": (kind, nums)} matched by each object's label."""
    found = {}
    for m in re.finditer(r'\{[^{}]*"(bbox_2d|point_2d)"\s*:\s*\[([^\]]*)\][^{}]*\}', text):
        obj = m.group(0).lower()
        shape = "rect" if "rect" in obj else "dot" if "dot" in obj else None
        nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))]
        kind = "box" if m.group(1) == "bbox_2d" else "point"
        if shape and shape not in found and len(nums) == (4 if kind == "box" else 2):
            found[shape] = (kind, nums)
    return found


def _center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def to_original(vals, hypothesis, size, resized):
    w, h = size
    if hypothesis == "a_norm1000":
        sx, sy = w / 1000, h / 1000
    elif hypothesis == "b_abs_original":
        sx = sy = 1.0
    else:
        sx, sy = w / resized[0], h / resized[1]
    return [v * (sx if i % 2 == 0 else sy) for i, v in enumerate(vals)]


def score(found, rect, dot, size, resized):
    """Mean pixel error per hypothesis. A box is compared corner by corner, a point with the shape's center."""
    truth = {"rect": list(rect), "dot": list(dot)}
    errs = {}
    for hyp in HYPOTHESES:
        diffs = []
        for shape, (kind, nums) in found.items():
            got = to_original(nums, hyp, size, resized)
            want = truth[shape]
            if kind == "point" and len(want) == 4:
                want = _center(want)
            if kind == "box" and len(want) == 2:
                got = _center(got)
            diffs += [abs(a - b) for a, b in zip(got, want)]
        errs[hyp] = statistics.mean(diffs) if diffs else None
    scored = {k: v for k, v in errs.items() if v is not None}
    return errs, (min(scored, key=scored.get) if scored else None)


def run_model(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    ip = processor.image_processor
    cell = ip.patch_size
    results = []
    for size in SIZES:
        im, rect, dot = make_image(*size)
        messages = [
            {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        ).to(model.device)
        _, gh, gw = inputs["image_grid_thw"][0].tolist()
        resized = (gw * cell, gh * cell)
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        errs, winner = score(parse(raw), rect, dot, size, resized)
        results.append(dict(size=size, truth=dict(rect=rect, dot=dot), resized=resized,
                            raw=raw, mean_err_px=errs, winner=winner))
        print(f"{model_id} {size[0]}x{size[1]} resized={resized[0]}x{resized[1]} winner={winner} "
              + " ".join(f"{k}={v:.1f}" if v is not None else f"{k}=n/a" for k, v in errs.items()))
    del model
    torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    args = ap.parse_args()
    report = {m: run_model(m) for m in args.model}
    verdict = {
        m: statistics.mode([r["winner"] for r in rs if r["winner"]] or [None]) for m, rs in report.items()
    }
    OUT.write_text(json.dumps({"prompt": PROMPT, "verdict": verdict, "runs": report}, indent=2))
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
