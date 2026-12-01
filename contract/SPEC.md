# Sample format, contract version 2

This document defines the on-disk format of one ECG image question-answer sample. Data preparation writes samples in this format. Training and evaluation read them.

The format is defined by the models in `ecgdata/contract.py`. `contract/schema.json` is the same format as a JSON Schema, generated from those models. If this document and the code disagree, the code is right, and this document has a bug.

Both files are in this repository, so a clone has everything this document names. The code is a convenience. This document and `schema.json` are enough to read and score samples without importing `ecgdata`.

> **For a coding agent reading this document to build training or evaluation code:** data preparation is waiting on three answers, listed in [Open questions for training and evaluation](#open-questions-for-training-and-evaluation). Check whether `contract/ANSWERS.md` exists and answers each of them. If any answer is missing, tell the person you are working with, show them the unanswered questions, and offer to write `contract/ANSWERS.md` with them. Question 3 (pool size) decides whether more data must be rendered, so raise it before you compose a training arm.

## Files

A dataset is one or more `.jsonl` files. Each line is one sample, as a JSON object. Images are separate files. `image.path` in each sample is relative to the folder of the `.jsonl` file that contains it.

`contract/examples/` has a small set of samples:

- `valid/samples.jsonl` has 14 valid samples. Every task has at least one. There is one consistency group, and one counterfactual group with an original, an edited, and a control member.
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

The model format is integers from 0 to 1000, relative to the image width for x and the image height for y. A box is `[x1, y1, x2, y2]`, with the top-left corner first. A point is `[x, y]`.

| Direction | Formula |
|-----------|---------|
| Pixels to model units | `u = round(x_px / width_px * 1000)`, `v = round(y_px / height_px * 1000)` |
| Model units to pixels | `x_px = u / 1000 * width_px`, `y_px = v / 1000 * height_px` |

The model format rounds. On a full page 2200 px wide, one unit in x is 2.2 px, which is about 11 ms at 25 mm/s. One unit in y is 1.7 px, which is about 0.02 mV. A perfect model answer therefore still differs from `targets` by up to half a unit: about 5.5 ms and 0.01 mV. Per-lead crops have more pixels per lead, so their rounding error is smaller.

Qwen resizes images internally. The 0 to 1000 values are relative to the image size, so the resize does not change them.

**The 0 to 1000 format is confirmed for `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`.** `ecgdata/probe_qwen_coords.py` showed each model a synthetic image with a red rectangle and a blue dot, at four sizes (1600×900, 900×1400, 2200×1700, 1280×1280). The prompt was "Locate the red rectangle and the blue dot, output their bbox_2d and point_2d coordinates in JSON format." Decoding was greedy, with thinking off. The script converted each answer to pixels under three hypotheses: 0 to 1000 normalized, absolute pixels of the original image, and absolute pixels of Qwen's resized image. Then it kept the hypothesis with the smallest error. The raw outputs and errors are in `ecgdata/probe_qwen_coords_result.json`.

| Model | Image size | Shape it answered with | Mean error, 0 to 1000 (px) | Mean error, absolute pixels (px) |
|-------|------------|------------------------|-----------------------------|----------------------------------|
| 4B | 1600×900 | `point_2d` | 8.7 | 161.1 |
| 4B | 900×1400 | `point_2d` | 21.1 | 138.0 |
| 4B | 2200×1700 | `point_2d` | 19.3 | 473.1 |
| 4B | 1280×1280 | `point_2d` | 24.0 | 128.0 |
| 9B | 1600×900 | `bbox_2d` | 2.3 | 187.9 |
| 9B | 900×1400 | `bbox_2d` | 19.6 | 101.3 |
| 9B | 2200×1700 | `bbox_2d` | 3.0 | 488.2 |
| 9B | 1280×1280 | `bbox_2d` | 161.3 | 15.3 |

Two details matter for training:

- The 9B model answered the square 1280×1280 image in absolute pixels, `[704, 256, 1000, 576]`, with x2 clipped at 1000. This was 1 of 8 answers. Fine-tuning on `answer.text` in the 0 to 1000 format teaches the format on every image, so the contract does not change.
- Without fine-tuning, the 4B model gave `point_2d` for both shapes, and the 9B model gave `bbox_2d` for both. Zero-shot baselines must therefore accept either key. Score a point against a box as the distance to the box center.

The `-Base` checkpoints were not probed. They are not instruction-tuned, so a zero-shot answer from them shows little about the format.

## Sample fields

A field the table marks "optional" may be left out, and then it takes its default. Every other field must be present, even when its value is `null`.

| Field | Type | Meaning |
|-------|------|---------|
| `sample_id` | string | Unique within a dataset. It does not change between rebuilds. |
| `contract_version` | `2` | The version of this format. |
| `image` | object | See [image](#image). |
| `source` | object | See [source](#source). |
| `task` | string | One of the tasks in [Tasks](#tasks). |
| `question` | object | See [question](#question). |
| `answer` | object | See [answer](#answer). |
| `targets` | list | Optional, default `[]`. Locations in the image. See [targets](#targets). |
| `reasoning` | object or `null` | Optional, default `null`. Step-by-step text written by Gemini from the true measurements: `{text, origin: "gemini"}`. `answer.text` never contains it. To train with reasoning, the assistant turn is `reasoning.text + "\n\n" + answer.text`, so the answer always comes last. |
| `render` | object or `null` | How the image was drawn from the signal. `null` for real scans and photos. See [render](#render). |
| `group` | object or `null` | Optional, default `null`. Links samples that belong together. See [group](#group). |
| `tags` | list of strings | Optional, default `[]`. For example `near_cutoff`: the true value the question depends on is within the scoring tolerance (20 ms or 0.05 mV) of a clinical cutoff, boundary included. Report scores on these samples as a separate subset as well as in the total. |

### image

| Field | Type | Meaning |
|-------|------|---------|
| `path` | string | Path to the image file, relative to the `.jsonl` file. Clean renders are PNG. Distorted renders are JPEG at quality 90, because their noise makes PNG files about 4 times larger. Real images keep the format of the source dataset. |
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
| `text` | string | The question shown to the model. "Lead II" means the lead II panel in the grid. "Lead II rhythm strip" means the long strip at the bottom of the page. |
| `template_id` | string | The template the question came from. Rephrased questions keep their template's id. |
| `wording` | `template` or `gemini_rephrase` | Whether `text` is the template itself or a Gemini rephrasing of it. |

### answer

| Field | Type | Meaning |
|-------|------|---------|
| `type` | string | Fixed by the task. See [Tasks](#tasks). |
| `value` | string, number, list of strings, or `null` | The value to score against. A number is in `unit`, and may be an integer or a float. `null` for `box` and `point` answers, whose location is in `targets`. |
| `unit` | `ms`, `mV`, `bpm`, or `null` | Fixed by the task. |
| `measure` | string or `null` | What a number answer measures, from [Measures](#measures). Required for `interval`, `amplitude`, and `measure_steps`. `null` for every other task. |
| `text` | string | The exact string the model is trained to produce. |

### targets

Each target is a point or a box, marked by `kind`.

| Field | Point | Box | Meaning |
|-------|-------|-----|---------|
| `kind` | `"point"` | `"box"` | |
| `panel` | integer or `null` | integer or `null` | Index into `render.panels`. Required when `render` is not `null`. |
| `lead` | string | string | The lead name. It equals the lead of that panel. |
| `beat` | integer, 1 or more | same | The beat number, counted from 1 from the left among the complete beats inside that panel. A PTB-XL beat is complete when all 12 of its fiducials exist and lie inside the panel's time window. A LUDB beat is complete when every wave the cardiologists labelled for it does. A beat cut off at either edge is not counted, even when its whole QRS is visible, so the number can differ from a count of visible QRS complexes (see [Known issues](DATASET_CARD.md#known-issues)). |
| `feature` | string | string | What is marked, for example `r_peak`, `qrs_onset_baseline`, or `qrs`. |
| `xy_px` | `[x, y]` | | Pixel position. |
| `box_px` | | `[x1, y1, x2, y2]` | Pixel box, top-left corner first. |
| `signal_ref` | `{t_s, mv}` or `null` | `{t_start_s, t_end_s, mv_min, mv_max}` or `null` | Optional, default `null`. The same location in signal time (seconds from the start of the record) and voltage. |

A target names a panel and not only a lead, because one lead can appear in two panels. On a standard page, lead II is in the grid and also in the rhythm strip at the bottom.

Only rendered images have targets. A sample with `render: null`, such as a real scan, has `targets: []`.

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

A **counterfactual** group has an original image and edited copies of it, drawn with the same seed and distortion. Every member asks the same question. An `edited` member changes the part of the signal that the question depends on, so its true answer changes. A `control` member changes a part that the question does not depend on, so its true answer stays the same. Each member has its own true `answer.value`. The expected change is the edited value minus the original value.

A **consistency** group asks for the same measurement of the same beat in the same lead twice. The `plain` member asks only for the value. The `pointed` member is a `measure_steps` sample that asks the model to mark the two points first. Scoring compares the value the model states with the value implied by the points it marks. Because of rounding, the two can differ by about 11 ms or 0.02 mV even for a perfect answer. See [Coordinates](#coordinates).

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

### Measures

`answer.measure` names what an `interval`, `amplitude`, or `measure_steps` answer measures. The measure fixes the unit and the clinical cutoffs used in [Scoring](#scoring). `MEASURES` in `ecgdata/contract.py` is the same table in code.

| `measure` | Meaning | `unit` | Clinical cutoffs |
|-----------|---------|--------|------------------|
| `rr` | RR interval | `ms` | none |
| `pr` | PR interval | `ms` | 120, 200 |
| `qrs` | QRS duration | `ms` | 120 |
| `qt` | QT interval, not corrected | `ms` | none |
| `qtc` | QT interval corrected for heart rate | `ms` | 450, 460, 500 |
| `p_amp` | P-wave amplitude | `mV` | none |
| `r_amp` | R-wave amplitude | `mV` | none |
| `s_amp` | S-wave amplitude | `mV` | none |
| `t_amp` | T-wave amplitude | `mV` | none |
| `st` | ST-segment level | `mV` | 0.1 |

The QTc cutoffs 450 and 460 are the usual limits for men and women. Samples carry no sex field, so all three QTc cutoffs apply to every sample.

`localize_box` and `box_wave` have the same format. `localize_box` is a perception question ("Where is the first T wave in lead V2?"). `box_wave` is a grounding instruction ("Box the T wave of beat 2 in lead II").

### Answer text for tasks with targets

Boxes and points use Qwen's grounding JSON. Each target becomes one object, in the order of `targets`. The `label` text describes the target for the reader. Scoring ignores it.

```text
[{"bbox_2d": [585, 193, 593, 253], "label": "QRS complex of beat 2"}]
[{"point_2d": [216, 737], "label": "R peak of beat 2"}]
```

A `measure_steps` answer has three lines. The first line is the two points as JSON. The second line is `Small boxes: ` and the number of small boxes between the points. The third line is the measurement name, a colon, the value, and the unit. The name has no colon and no digits.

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

Counterfactual groups and the pointing test set use test-fold records only.

The split manifest, `data/manifests/split_manifest.csv`, lists every PTB-XL record with its `record_id`, `patient_id`, `strat_fold`, `split`, `excluded`, and `exclusion_reason`. An excluded record never appears in `train`. The reasons are:

| `exclusion_reason` | Meaning |
|--------------------|---------|
| `ecgbench` | ECGBench uses the record. All 2,082 such records are in fold 10, so this removes nothing from `train`. |
| `ecg_image_db` | ECG-Image-Database has a real scan or photo of the record. |
| `ecgbench_patient`, `ecg_image_db_patient` | Another record of the same patient has the reason before the suffix. |

A record can have more than one reason, separated by `;`. To check samples against the manifest as well, run `python -m ecgdata.validate --manifest data/manifests/split_manifest.csv PATH`. A PTB-XL sample then fails E07 when its record is missing from the manifest, when its patient, fold, or split differ from the manifest, or when an excluded record is in `train`.

## Validator rules

| Code | Rule |
|------|------|
| E01 | The line is valid JSON and matches the schema. A sample that fails E01 gets no further checks. |
| E02 | The image file exists, and its size and `sha256` match `image`. |
| E03 | Every target is inside the image, and every box has `x1 < x2` and `y1 < y2`. When `render` is not `null`, `panel` is a valid index, `lead` equals the panel's lead, and `signal_ref` times are inside the panel's time window. When `render` is `null`, `targets` is empty. |
| E04 | The coordinates in `answer.text` match `targets` in number, kind, and order, each within 1 unit of the 0 to 1000 conversion. |
| E05 | Each target with a `signal_ref` is within 0.5 px of the position computed by the [mapping](#signal-to-pixel-mapping). |
| E06 | The answer type, unit, value, and targets match the task's row in [Tasks](#tasks). `measure` is present exactly when the task needs one, and its unit in [Measures](#measures) equals `answer.unit`. |
| E07 | `split` and `strat_fold` follow [Splits](#splits). With `--manifest`, PTB-XL samples also match the split manifest. |
| E08 | When `reasoning` is present and the value is a number, the reasoning contains that number, within 0.5, or within 0.005 for mV. |
| E09 | `sample_id` values are unique, every group has at least 2 members, and every role is valid for its group kind. These checks cover all files passed in one run. |

## Using a sample for training

A sample becomes one Qwen chat exchange:

```python
messages = [
    {"role": "user", "content": [
        {"type": "image", "image": str((jsonl_dir / s.image.path).resolve())},
        {"type": "text", "text": s.question.text},
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": s.answer.text}]},
]
```

The contract has no system prompt.

Train on samples with `split` equal to `train`. Use `val` to choose checkpoints, and `test` only for the final evaluation. Group members, scans with `render: null`, and rephrased questions are ordinary samples. They need no special handling in training.

The proposal already fixes some training choices, and the contract follows it:

- **Thinking mode is off** for training and scoring. The coordinate probe also ran with thinking off.
- **Reasoning is an ablation, not a per-sample choice.** The Gemini comparison has three settings: template questions only, rephrased questions, and rephrased questions plus reasoning. A run either uses `reasoning` on every sample that has it, or on none. For the first two settings, filter on `question.wording` and drop `reasoning`.
- **Resolution is an ablation.** The proposal compares full pages with per-lead crops and higher pixel budgets. The contract allows any image size, and coordinates in model units do not depend on `min_pixels` or `max_pixels`. A full page is 2200×1700 px.
- **Task mix is the three training arms**: diagnosis only, perception only, and perception then diagnosis, each with the same total number of samples.

Training decides the rest, such as loss masking, the pixel budgets to compare, and the ratios inside each arm.

### Composing arms from the frozen pools

The data is frozen as pools, not as arms. [`DATASET_CARD.md`](DATASET_CARD.md) says where to get the pools, how to unpack them, and the hash of every file. Before you compose an arm:

- **Check the hashes** in the card, so every run uses the same files.
- **Unpack the images to local disk**, for example `/content` on Colab, not to Drive. Reading 100,000 images from Drive is slow.
- **Pick files by task.** Each split has `perception.jsonl` (every task except `diagnosis`) and `diagnosis.jsonl`. Train and val also have `gemini.jsonl` for the Gemini ablation.
- **Know how many unique samples each task has.** Train holds 24,368 diagnosis samples, one per rendered page. Count, rate, and localize have about 24,000 each; layout, point, box, and steps about 48,000; amplitude 73,000; comparison 91,000; interval 114,000. An arm that needs more of a task than this repeats samples. Decide whether that is acceptable, or lower the budget. In particular, a 50,000-sample diagnosis-only arm would show each sample about twice.
- **Do not use `layout` or `comparison` as evidence that a model reads the image.** Both can be answered from the question alone. See [Known issues](DATASET_CARD.md#known-issues) in the card. Balancing "yes" and "no" does not fix `comparison`, because the cutoff in the question gives the answer away.
- **Read the beat numbering issue** in [Known issues](DATASET_CARD.md#known-issues) before you report `point_fiducial`, `box_wave` or `localize_box`.
- **Clean and distorted pages of a record share labels.** 8,000 train records have both a clean page and a distorted page (sample IDs with `_d`). Both are in train, so this is not leakage, but it does count twice toward an arm's budget. Filter on `_d` in `sample_id` (distorted pages are also the `.jpg` images) to train on clean pages only, or to weight the two kinds.
- **Use Gemini variants instead of their originals, not as well.** Each sample in `gemini.jsonl` is a variant of a sample in the pools: same image, same answer. A `__gr` sample has a rephrased question, and an `__rs` sample adds `reasoning`. For the "rephrased" setting, put the `__gr` sample in place of its original, so the arm keeps its budget. A variant has the original's `sample_id` plus that suffix. Variants carry no `group`.
- **Keep test for the end.** The test pool and the four test sets in `test_sets/` are for final evaluation only. Training never contains a record, or a patient, that is in ECGBench or the ECG-Image-Database. The test pool does contain them, because they are in the test fold.

## Scoring

Score against `answer.value` and `targets`, not against `answer.text`. The metrics below come from the proposal. Training and evaluation own the final scoring code. Change the rules in this section only together with data preparation, so that every scorer agrees.

| Task | Metric from the proposal |
|------|--------------------------|
| `layout` | Exact match |
| `comparison` | Exact match. Report it next to the question-only baseline, and leave it out of averages (see [Known issues](DATASET_CARD.md#known-issues)) |
| `count` | Exact match, and within ±1 |
| `rate` | Absolute error in bpm |
| `interval` | Within ±20 ms, and on the correct side of each clinical cutoff |
| `amplitude` | Within ±0.05 mV, and on the correct side of each clinical cutoff |
| `localize_box`, `box_wave` | IoU with the target box, in pixels |
| `point_fiducial` | Distance to the target point, converted to ms and mV |
| `measure_steps` | Each step separately: each point as in `point_fiducial`, then the value as in `interval` or `amplitude` |
| `diagnosis` | Accuracy, F1, and AUC, as ECGBench reports them |

The clinical cutoffs come from `answer.measure` in [Measures](#measures).

The rules for numbers:

- **Reading the output.** Take the number on the last line of the model output, followed by its unit. For `measure_steps`, read the points from the first line that holds `point_2d` objects. Zero-shot models may answer with `point_2d` or `bbox_2d`. Score a box against a point by the box center.
- **Malformed output.** An output with no readable value or point counts as wrong on every metric. It stays in the denominator.
- **Tolerance.** An error equal to the tolerance passes. With a truth of 160 ms, 180 ms is within ±20 ms.
- **Cutoffs.** For each cutoff `c` of the measure, the answer is on the correct side when `(prediction >= c) == (truth >= c)`. A value equal to the cutoff counts as above it. Check every cutoff of the measure, and report each one, as well as whether all of them are correct.
- **Report each metric separately.** For example, `interval` gives the share within ±20 ms, the share correct for each cutoff, and the share correct for all cutoffs.

To convert a pointing error to time and voltage, first convert the predicted point from model units to pixels. Then map the predicted pixel and the target pixel through the inverse homography, back to the undistorted page. Divide the x difference by the panel's `px_per_s` and the y difference by its `px_per_mv`. Use the panel named in `targets[].panel`. With the identity homography, the inverse step changes nothing.

## Changes to this format

Only data preparation changes this format. Every change raises `contract_version`, regenerates `schema.json` with `python -m ecgdata.contract > contract/schema.json`, and goes in a commit whose message starts with `contract:`.

## Open questions for training and evaluation

Data preparation needs these answers to size and shape the data.

Write the answers in `contract/ANSWERS.md`. Training and evaluation own that file, and data preparation only reads it, so both sides can work on main without conflicts. For each question, give the question number, the answer, and the date. Data preparation then moves each decision into this document.

A coding agent can do this step. If you are that agent: answer what you can from the training code, ask the person you are working with for the rest, and write `contract/ANSWERS.md` only after they agree with each answer. Answer question 3 before you compose a training arm.

1. **Spec gaps.** Read this document and the examples, and run the validator on `contract/examples`. List every point where this document did not decide something and you had to choose, with what you chose. If you work with a coding agent, ask it to make this list.
2. **Resolution comparison.** Which image resolutions or `max_pixels` settings will you compare, and do you want per-lead crops for training? If so, at what size? The frozen pools are full pages at 2200×1700 px. Per-lead crops exist only as a test set (`test_sets/crops`, 980 samples at native and doubled size). Training crops can be cut from the pools without rendering again (`python -m ecgdata.crops`). A page rendered at a higher resolution would need a new render.
3. **Pool size.** The frozen pools hold the unique samples per task listed in [Composing arms from the frozen pools](#composing-arms-from-the-frozen-pools). Is that enough for your arm budget? If an arm needs more unique samples of a task than the pool has (most likely diagnosis, at 24,368), tell us. Every train record is already rendered, so more samples would be new pages of the same records, drawn with a new seed: a second clean page of every train record adds 16,368 diagnosis samples in about 4 hours on Colab.
