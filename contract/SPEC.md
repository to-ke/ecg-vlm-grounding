# Sample format, contract version 1

This document defines the on-disk format of one ECG image question-answer sample. Data preparation writes samples in this format. Training and evaluation read them.

The format is defined by the models in `ecgdata/contract.py`. `contract/schema.json` is the same format as a JSON Schema, generated from those models. If this document and the code disagree, the code is right, and this document has a bug.

## Files

A dataset is one or more `.jsonl` files. Each line is one sample, as a JSON object. Images are separate files. `image.path` in each sample is relative to the folder of the `.jsonl` file that contains it.

`contract/examples/` has a small set of samples:

- `valid/samples.jsonl` has 10 valid samples, one or more per kind of sample.
- `broken/E0N_*.jsonl` has one file per validator rule. Each file breaks only that rule.
- `images/placeholder.png` is a blank grid that every example uses. The examples check geometry, so the picture does not show an ECG.

## Validate a dataset

Run the validator on files or folders:

```sh
pip install -r ecgdata/requirements.txt
python -m ecgdata.validate path/to/dataset/
```

The command exits with 0 when every sample is valid. Otherwise it exits with 1 and prints one line per problem, in the form `file:line sample_id CODE message`. The codes are listed in [Validator rules](#validator-rules).

To read samples in Python as typed objects:

```python
from ecgdata.contract import Sample

samples = [Sample.model_validate_json(line) for line in open(path) if line.strip()]
```

## Coordinates

Every location is stored twice, for two different readers.

| Where | Units | Used for |
|-------|-------|----------|
| `targets[].xy_px` and `targets[].box_px` | Float pixels of the stored image | Scoring. Distances convert back to ms and mV. |
| `answer.text` | The model's own output format | Training. It is the exact string the model learns to produce. |

Pixel coordinates start at the top-left corner of the image. x points right and y points down. Values are continuous, so `x = 10.5` is halfway across the eleventh pixel column.

The model format is integers from 0 to 1000, relative to the image width for x and the image height for y. To convert from pixels, compute `round(x_px / width_px * 1000)` and `round(y_px / height_px * 1000)`. A box is `[x1, y1, x2, y2]`, with the top-left corner first. A point is `[x, y]`.

**The 0 to 1000 format is provisional.** It is the format the Qwen3-VL report documents. It is not yet confirmed for the Qwen3.5 checkpoints we train. `ecgdata/probe_qwen_coords.py` settles the question on Colab. If the probe shows another format, `contract_version` goes up, and `answer.text` changes. `targets` stays the same.

## Sample fields

All fields are required unless the table says "optional". A field that may be `null` must still be present.

| Field | Type | Meaning |
|-------|------|---------|
| `sample_id` | string | Unique within a dataset. It does not change between rebuilds. |
| `contract_version` | `1` | The version of this format. |
| `image` | object | See [image](#image). |
| `source` | object | See [source](#source). |
| `task` | string | One of the tasks in [Tasks](#tasks). |
| `question` | object | See [question](#question). |
| `answer` | object | See [answer](#answer). |
| `targets` | list | Optional, default `[]`. Locations in the image. See [targets](#targets). |
| `reasoning` | object or `null` | Optional. Step-by-step text written by Gemini from the true measurements: `{text, origin: "gemini"}`. |
| `render` | object or `null` | How the image was drawn from the signal. `null` for real scans and photos. See [render](#render). |
| `group` | object or `null` | Optional. Links samples that belong together. See [group](#group). |
| `tags` | list of strings | Optional, default `[]`. For example `near_cutoff`, which marks a true value within one small box of a clinical cutoff. |

### image

| Field | Type | Meaning |
|-------|------|---------|
| `path` | string | Path to the PNG file, relative to the `.jsonl` file. |
| `width_px`, `height_px` | integer | Size of the image file. |
| `sha256` | string | Hash of the image file, 64 lowercase hex characters. |

### source

| Field | Type | Meaning |
|-------|------|---------|
| `dataset` | `ptbxl`, `ludb`, or `ecg_image_db` | Where the signal or scan comes from. |
| `record_id` | string | The record id in that dataset. |
| `patient_id` | string | The patient id in that dataset. |
| `strat_fold` | integer 1 to 10, or `null` | The PTB-XL stratified fold. Required for `ptbxl`. Must be `null` for the other datasets. |
| `split` | `train`, `val`, or `test` | See [Splits](#splits). |

### question

| Field | Type | Meaning |
|-------|------|---------|
| `text` | string | The question shown to the model. |
| `template_id` | string | The template the question came from. Rephrased questions keep their template's id. |
| `wording` | `template` or `gemini_rephrase` | Whether `text` is the template itself or a Gemini rephrasing of it. |

### answer

| Field | Type | Meaning |
|-------|------|---------|
| `type` | string | Fixed by the task. See [Tasks](#tasks). |
| `value` | string, number, list of strings, or `null` | The value to score against. `null` for `box` and `point` answers, whose location is in `targets`. |
| `unit` | `ms`, `mV`, `bpm`, or `null` | Fixed by the task. |
| `text` | string | The exact string the model is trained to produce. |

### targets

Each target is a point or a box, marked by `kind`.

| Field | Point | Box | Meaning |
|-------|-------|-----|---------|
| `kind` | `"point"` | `"box"` | |
| `panel` | integer or `null` | integer or `null` | Index into `render.panels`. Required when `render` is not `null`. |
| `lead` | string | string | The lead name. It equals the lead of that panel. |
| `beat` | integer, 1 or more | same | The beat number, counted from 1 among the complete beats inside that panel. |
| `feature` | string | string | What is marked, for example `r_peak`, `qrs_onset_baseline`, or `qrs`. |
| `xy_px` | `[x, y]` | | Pixel position. |
| `box_px` | | `[x1, y1, x2, y2]` | Pixel box, top-left corner first. |
| `signal_ref` | `{t_s, mv}` or `null` | `{t_start_s, t_end_s, mv_min, mv_max}` or `null` | The same location in signal time (seconds from the start of the record) and voltage. |

A target names a panel and not only a lead, because one lead can appear in two panels. On a standard page, lead II is in the grid and also in the rhythm strip at the bottom.

### render

| Field | Type | Meaning |
|-------|------|---------|
| `renderer`, `renderer_version`, `seed` | string, string, integer | What drew the image, and the random seed. The same values reproduce the same image. |
| `paper_speed_mm_s`, `gain_mm_per_mv` | number | Usually 25 and 10. |
| `panels` | list | One entry per drawn lead strip: `{lead, t_start_s, t_end_s, x0_px, px_per_s, baseline_y_px, px_per_mv}`. |
| `homography` | 3×3 list of numbers | The geometric distortion, row by row. It maps the undistorted page to the stored image. The identity matrix means no distortion. |

### group

| Field | Type | Meaning |
|-------|------|---------|
| `group_id` | string | Shared by every member of the group. |
| `kind` | `counterfactual` or `consistency` | What links the members. |
| `role` | string | `original`, `edited`, or `control` for `counterfactual`. `plain` or `pointed` for `consistency`. |
| `edit` | string or `null` | Optional. For an `edited` or `control` member, a short name of the signal edit, for example `rr_scaled_0.75`. |

A **counterfactual** group has an original image and edited copies of it, drawn with the same seed and distortion. An `edited` member changes the lead that the question asks about, so its answer should change. A `control` member changes a different lead, so its answer should stay the same.

A **consistency** group asks for the same measurement twice. The `plain` member asks only for the value. The `pointed` member is a `measure_steps` sample that asks the model to mark the points first. Scoring compares the stated value with the marked points.

## Tasks

The task decides the answer type, the unit, and the targets. Use this table for lookup. `TASKS` in `ecgdata/contract.py` is the same table in code.

| `task` | `answer.type` | `value` | `unit` | `targets` | Example `answer.text` |
|--------|---------------|---------|--------|-----------|-----------------------|
| `layout` | `label` | string | `null` | none | `II` |
| `count` | `integer` | integer | `null` | none | `12` |
| `rate` | `bpm` | number | `bpm` | none | `75 bpm` |
| `interval` | `ms` | number | `ms` | none | `160 ms` |
| `amplitude` | `mV` | number | `mV` | none | `1.2 mV` |
| `comparison` | `yes_no` | `"yes"` or `"no"` | `null` | none | `yes` |
| `diagnosis` | `label_set` | list of strings | `null` | none | `NORM, SR` |
| `localize_box` | `box` | `null` | `null` | 1 box | see below |
| `box_wave` | `box` | `null` | `null` | 1 box | see below |
| `point_fiducial` | `point` | `null` | `null` | 1 point | see below |
| `measure_steps` | `steps` | number | `ms` or `mV` | 2 points | see below |

`diagnosis` values are PTB-XL SCP statement codes.

### Answer text for tasks with targets

Boxes and points use Qwen's grounding JSON. Each target becomes one object, in the order of `targets`:

```text
[{"bbox_2d": [585, 193, 593, 253], "label": "QRS complex of beat 2"}]
[{"point_2d": [216, 737], "label": "R peak of beat 2"}]
```

A `measure_steps` answer has three lines. The first line is the two points as JSON. The second line is the number of small boxes between them. The third line is the measurement, with a free-text name, its value, and its unit:

```text
[{"point_2d": [219, 757], "label": "R peak of beat 2"}, {"point_2d": [292, 756], "label": "R peak of beat 3"}]
Small boxes: 20.5
RR interval: 820 ms
```

One small box is 40 ms across or 0.1 mV high, at 25 mm/s and 10 mm/mV.

## Signal-to-pixel mapping

When `render` is not `null`, every signal point has a known pixel position. Panel `p` draws its lead from `t_start_s` to `t_end_s`. A signal point at time `t` seconds and voltage `v` mV first lands on the undistorted page at:

```text
cx = x0_px + (t - t_start_s) * px_per_s
cy = baseline_y_px - v * px_per_mv
```

The homography `H` then moves the point to the stored image:

```text
[X, Y, W] = H · [cx, cy, 1]
x = X / W
y = Y / W
```

`ecgdata.contract.signal_to_pixel(render, panel, t_s, mv)` computes these steps. For a box, map the four corners of the signal box and take the smallest rectangle that holds them. `ecgdata.contract.signal_box_to_pixel_box` does this.

## Splits

| `dataset` | Rule |
|-----------|------|
| `ptbxl` | `strat_fold` 1 to 8 is `train`, 9 is `val`, and 10 is `test`. This is the split that PTB-XL recommends, and it keeps each patient in one split. |
| `ludb` | Always `test`. |
| `ecg_image_db` | Always `test`. |

Counterfactual groups and the pointing test set use test-fold records only. A later data change adds an exclusion list: PTB-XL records that ECGBench uses, and PTB-XL records that appear in ECG-Image-Database. Those records never appear in `train`.

## Validator rules

| Code | Rule |
|------|------|
| E01 | The line is valid JSON and matches the schema. A sample that fails E01 gets no further checks. |
| E02 | The image file exists, and its size and `sha256` match `image`. |
| E03 | Every target is inside the image, and every box has `x1 < x2` and `y1 < y2`. When `render` is not `null`, `panel` is a valid index, `lead` equals the panel's lead, and `signal_ref` times are inside the panel's time window. When `render` is `null`, `panel` is `null`. |
| E04 | The coordinates in `answer.text` match `targets` in number, kind, and order, each within 1 unit of the 0 to 1000 conversion. |
| E05 | Each target with a `signal_ref` is within 0.5 px of the position computed by the [mapping](#signal-to-pixel-mapping). |
| E06 | The answer type, unit, value, and targets match the task's row in [Tasks](#tasks). |
| E07 | `split` and `strat_fold` follow [Splits](#splits). |
| E08 | When `reasoning` is present and the value is a number, the reasoning contains that number, within 0.5, or within 0.005 for mV. |
| E09 | `sample_id` values are unique, every group has at least 2 members, and every role is valid for its group kind. These checks cover all files passed in one run. |

## Using a sample for training

A sample becomes one Qwen chat exchange:

```python
messages = [
    {"role": "user", "content": [
        {"type": "image", "image": str(jsonl_dir / s.image.path)},
        {"type": "text", "text": s.question.text},
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": s.answer.text}]},
]
```

For scoring, read `answer.value` and `targets`, not `answer.text`. The proposal's tolerances are ±20 ms and ±0.05 mV for measurements, and IoU for boxes. To convert a pointing error to time and voltage, divide the pixel error by the panel's `px_per_s` or `px_per_mv`. This conversion is exact only when the homography is the identity. With a distortion, map the predicted pixel back through the inverse homography first.

## Changes to this format

Only data preparation changes this format. Every change raises `contract_version`, regenerates `schema.json` with `python -m ecgdata.contract > contract/schema.json`, and goes in a commit whose message starts with `contract:`.
