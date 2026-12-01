# Data preparation plan: small verifiable changes

Goal: turn the data half of the proposal (Data sources, Synthetic perception data, Fine-grained grounding, Leakage controls) into changes that each end in a check, in dependency order. Change 1 is a data contract the training/eval partner can build against before any pipeline exists.

Status: change 1 built and probed (partner read-through pending). OpenSpec is not used. Each change's `/opsx:propose` block is kept only as a summary of its what, why, done check, and dependencies.

## Landing order and dependency graph

| # | Change | Depends on | Can run in parallel with | Partner handoff |
|---|--------|-----------|--------------------------|-----------------|
| 1 | `ecg-data-contract` | none | none | **Yes**: spec, examples, validator |
| 2 | `ptbxl-split-manifest` | 1 | 3, 4 | Split manifest |
| 3 | `ptbxl-plus-agreed-labels` | 1 | 2, 4 | none |
| 4 | `clean-render-with-mapping` | 1 | 2, 3 | none |
| 5 | `perception-template-samples` | 2, 3, 4 | none | none |
| 6 | `pilot-question-set` | 5 | 7, 8, 9 | **Yes**: pilot set for zero-shot runs |
| 7 | `grounding-template-samples` | 5 | 6, 8, 9 | none |
| 8 | `geometric-distortions-with-labels` | 4 | 5, 6, 7, 9 | none |
| 9 | `gemini-rephrase-and-filter` | 5 | 6, 7, 8 | none |
| 10 | `ludb-pointing-test-set` | 2, 4, 7 | 11, 12 | **Yes**: test set |
| 11 | `ecg-image-db-real-test-set` | 2, 3 | 10, 12 | **Yes**: test set |
| 12 | `counterfactual-pairs` | 3, 7, 8 | 10, 11 | **Yes**: test set |
| 13 | `lead-crop-variants` | 7, 8 | 10, 11, 12 | none |
| 14 | `training-pools-freeze` | 5–13 | none | **Yes**: frozen train/val/test pools |

```
1 ─┬─ 2 ──────────────┬─ 5 ─┬─ 6
   ├─ 3 ──────────────┤     ├─ 7 ─┬─ 10
   └─ 4 ─┬────────────┘     └─ 9  ├─ 12 (also needs 8)
         └─ 8 ────────────────────┴─ 13
   2,3 ── 11
   everything ── 14
```

Paths each change may touch (proposed layout):

- `contract/`: the spec, JSON schema, and example samples. Change 1 owns it. Later changes edit it only through a versioned contract bump.
- `ecgdata/`: the Python package. Each change adds one module (`validate.py`, `splits.py`, `labels.py`, `render.py`, `templates.py`, ...).
- `data/`: generated outputs. Never committed, so it goes in `.gitignore`.
- `ecgdata/tests/`: one test file per module.

## How verification works here

The playbook's three boxes map to this project as follows:

- **Unit**: tests on small fixtures.
- **Live**: run the change on real PTB-XL / PTB-XL+ / LUDB / ECG-Image-Database records and check a stated pass condition on the output.
- **Perf**: only where it matters, which is render throughput and Gemini spend. Elsewhere the box reads `skip: no perf surface`.

From change 2 onward, every generated sample must pass the change 1 validator. That one rule is the check that holds the whole sequence together.

---

## 1. `ecg-data-contract`

- [ ] Depends on: nothing.
- [ ] Files: `contract/SPEC.md`, `contract/schema.json`, `contract/examples/`, `ecgdata/validate.py`, `ecgdata/tests/test_validate.py`.
- [ ] Builds the exact on-disk format of one sample, hand-written examples, and a validator.

**Step 0, before writing the spec: confirm the coordinate format.** Evidence so far (inferred, not yet run): the Qwen3-VL technical report says grounding moved to integer coordinates normalized to [0, 1000] relative to the original image, with `bbox_2d: [x1, y1, x2, y2]` and `point_2d: [x, y]`, a change from Qwen2.5-VL's absolute pixels. Third-party Qwen3.5 tooling assumes the same. I found no official Qwen3.5 model card that states it. Settle it by running the chosen checkpoint zero-shot on 3 or 4 images that contain an obvious object (not an ECG). Ask it for a box and a point in JSON, then check which convention puts the box on the object. Record the checkpoint id, the prompt, the raw output, and the verdict in `SPEC.md`. This takes about 10 minutes on Colab and decides the answer format for every later change.

**Proposed sample shape** (one JSON object per line in a `.jsonl` file, with the image in a file beside it):

| Field | Meaning |
|-------|---------|
| `sample_id` | Unique and stable. Built from source, record, render, and question ids. |
| `contract_version` | Starts at `1`. |
| `image` | `{path, width_px, height_px, sha256}`. The path is relative to the `.jsonl` file. |
| `source` | `{dataset: ptbxl \| ludb \| ecg_image_db, record_id, patient_id, strat_fold, split: train \| val \| test}` |
| `task` | One of: `layout`, `count`, `rate`, `interval`, `amplitude`, `comparison`, `localize_box`, `point_fiducial`, `box_wave`, `measure_steps`, `consistency`, `diagnosis`. |
| `question` | `{text, template_id, wording: template \| gemini_rephrase}` |
| `answer` | `{type, value, unit, text}`. `type` is one of `label`, `integer`, `bpm`, `ms`, `mV`, `yes_no`, `box`, `point`, `steps`. `value` is the number or label used for scoring. `text` is the exact string the model is trained to produce. |
| `targets` | Pixel-space ground truth for scoring. A list of `{kind: point \| box, lead, beat, wave_or_fiducial, xy_px or box_px, signal_ref: {t_s, mV}}`. |
| `reasoning` | Optional `{text, origin: gemini}`. Its numbers must match `answer`. |
| `render` | `{renderer, renderer_version, seed, paper_speed_mm_s, gain_mm_mV, panels: [...], homography}`. Set to `null` for real scans. |
| `pair` | Optional `{pair_id, role: original \| edited \| control, edit}`, for counterfactual pairs. |

**Signal-to-pixel mapping.** Each panel stores `{lead, t_start_s, t_end_s, x0_px, px_per_s, baseline_y_px, px_per_mV}` in clean-canvas coordinates. One 3×3 `homography` maps the clean canvas to the final image. It is the identity matrix when no geometric distortion was applied. A signal point `(lead, t, mV)` maps to `H · (x0 + (t − t_start)·px_per_s, baseline − mV·px_per_mV, 1)`. Pixel coordinates are continuous, with the origin at the top-left corner of the image and y pointing down. Beats are numbered from 1, counting complete beats visible inside that lead's panel.

**Two coordinate spaces, kept on purpose.** `targets` holds exact float pixels, so scoring can convert distance back to ms and mV. `answer.text` holds what the model emits, in the checkpoint's format from step 0. The validator checks that the two agree. Pixels stay canonical because crops (change 13) and resizing would otherwise need every label rewritten by hand. Resolution note (corrected after the cold read): on a render about 2200 px wide, one unit of a 0–1000 grid is about 2.2 px, roughly 11 ms at 25 mm/s. Rounding alone puts a perfect answer up to about 5.5 ms off, a quarter of the ±20 ms tolerance. Score points in pixels against `targets`. Per-lead crops (change 13) shrink the error.

**Validator rules.** Each rule has an error code, so a failure names what broke:

1. Schema: required fields, enums, and types.
2. The image exists, its size matches `width_px`/`height_px`, and its sha256 matches.
3. Every target lies inside the image bounds. Every box has `x1 < x2` and `y1 < y2`.
4. `answer.text` parses in the checkpoint format and matches `targets` to within 1 grid unit.
5. Mapping consistency: every target that has a `signal_ref` maps through `render` to its `xy_px` within 0.5 px.
6. `answer.type` and `unit` agree with `task`. Example: `interval` requires `ms`.
7. The split agrees with the fold rule (folds 1–8 train, 9 val, 10 test) and with the exclusion list once change 2 exists.
8. Any number in `reasoning` that names a measurement equals `answer.value` within tolerance.

**Examples.** About 8 valid samples. Together they cover one perception task, one grounding point, one grounding box, one step-by-step measurement, one diagnosis, one counterfactual pair member, and one real-scan sample with `render: null`. Add one broken sample per rule. The examples share one small placeholder PNG (decided). The validator checks geometry, not image content.

- [x] Unit: `pytest ecgdata/tests/test_validate.py`. The valid examples pass, and each broken example fails with its own error code and no other.
- [x] Live: `python -m ecgdata.validate contract/examples/valid` exits 0. `python -m ecgdata.validate contract/examples/broken` exits non-zero and lists one error per file.
- [x] Cold read: an agent with only SPEC.md and the examples wrote a loader and a scorer. Its 13 findings were fixed in commit "fix: close gaps found by a cold read".
- [x] Step 0 probe run on Colab (L4, 2026-11-25). Qwen3.5-4B and -9B both answer in 0 to 1000 units, so the coordinate format did not change. Verdict and raw outputs are in SPEC.md and `ecgdata/probe_qwen_coords_result.json`.
- [x] Second cold read (2026-11-25): a fresh agent with only `contract/` and the validator wrote the Qwen conversion and the `interval` scorer, and listed 18 assumptions. The fixes are contract version 2: `answer.measure` with a measures table of units and cutoffs, closed lists for `unit` and `role`, exact scoring rules, the reasoning separator, a list of choices left to training, and a control example. This stands in for the partner's read and does not replace it.
- [ ] Live: the partner reads `SPEC.md` cold and writes the Qwen chat-message conversion and the scorer for one task with no help from me. Any question they ask becomes a spec edit.
- [ ] Perf: skip, no perf surface.

```
/opsx:propose ecg-data-contract
What & why: Define the exact on-disk format of one training/eval sample (image, question, typed answer, pixel targets, signal-to-pixel mapping, record/patient/fold/split ids, optional counterfactual pair) plus hand-written examples and a validator. Coordinates are canonical float pixels in `targets` and the chosen Qwen checkpoint's native format (confirmed by a zero-shot probe, expected 0–1000 normalized bbox_2d/point_2d) in the answer text, and the validator checks they agree. This lets the training/eval partner build loaders and scorers before the data pipeline exists, and gives every later data change one gate.
Done when: the validator exits 0 on contract/examples/valid, exits non-zero on contract/examples/broken with exactly one distinct error code per broken file, and the partner can write a loader and one scorer from SPEC.md without asking questions.
Depends on: none.
```

---

## 2. `ptbxl-split-manifest`

- [x] Depends on: 1, for the id and split fields.
- [x] Files: `ecgdata/exclusions.py`, `ecgdata/splits.py`, `ecgdata/tests/test_splits.py`, `data/manifests/split_manifest.csv` (generated).
- [x] Builds one table: `record_id, patient_id, strat_fold, split, excluded, exclusion_reason`. Splits use PTB-XL's recommended `strat_fold`. It excludes records used by ECGBench's PTB-XL tasks and every PTB-XL record that appears in ECG-Image-Database. Both lists are pulled from those datasets' published files, not typed by hand.

- [x] Unit: a fixture where one patient has records in two folds. The split follows the fold, and no patient lands in two splits.
- [x] Live: on full PTB-XL, assert zero `patient_id` overlap between splits, zero excluded records in train, and a record count that matches the PTB-XL release. Report how many records each exclusion removes.
- [ ] Perf: skip, no perf surface.

**Change 2 notes (run 2026-11-25).**

- Build: `python -m ecgdata.exclusions` fetches the two id lists into `data/raw/exclusions/`. It reads ECGBench rows through the Hugging Face datasets-server API, and it reads the ECG-Image-Database file listing from the end of the 33 GB Kaggle zip with range requests, without downloading the images. Then run `python -m ecgdata.splits --exclude ecgbench data/raw/exclusions/ecgbench.txt --exclude ecg_image_db data/raw/exclusions/ecg_image_db.txt`.
- Live result: 21,799 records and 18,869 patients, matching the release. Train 17,418, val 2,183, test 2,198. Zero patients in more than one split, and zero excluded records in the training pool, which has 16,368 records.
- ECGBench uses 2,082 PTB-XL records from its `ptb-test`, `ptb-test-report`, and `ecgqa-test` subsets. All are in fold 10, so the exclusion removes nothing from train.
- ECG-Image-Database has 977 PTB-XL records (its `D0` folder) in folds 1 to 10: 779 train, 88 val, 110 test.
- Exclusion is extended to the patient. Another 342 records (271 train) share a patient with an ECG-Image-Database record, and 27 test records share one with ECGBench. In all, 3,277 records are excluded, 1,050 of them from train.
- The validator's split rule uses the manifest through `--manifest`. The fold-to-split rule moved to `ecgdata.contract.ptbxl_split`, so the validator and the manifest share it.
- ECG-Image-Database is licensed CC BY-ND 4.0 (no derivatives). Change 11 must check what that allows before it crops or edits the scans.

```
/opsx:propose ptbxl-split-manifest
What & why: Build one manifest assigning every PTB-XL record to train/val/test by its recommended strat_fold, and mark records used by ECGBench or present in ECG-Image-Database as excluded from training. Every later change reads split and exclusion from this table, so leakage is controlled in one place instead of in each generator.
Done when: on full PTB-XL the manifest has zero patient overlap across splits, zero excluded records in train, a record count matching the release, and a per-reason exclusion count; the contract validator's split rule uses it.
Depends on: ecg-data-contract.
```

---

## 3. `ptbxl-plus-agreed-labels`

- [x] Depends on: 1, for units and field names.
- [x] Files: `ecgdata/sources.py`, `ecgdata/labels.py`, `ecgdata/tests/test_labels.py`, `data/labels/` (generated).
- [x] Builds the per-record measurement table (PR, QRS, QT/QTc, RR, amplitudes) from PTB-XL+. A value is kept only when at least 2 of Uni-G, 12SL, and ECGDeli agree within ±20 ms (intervals) or ±0.05 mV (amplitudes), and the stored value is the mean of the agreeing algorithms. It also extracts ECGDeli per-beat, per-lead fiducials (P onset, QRS onset/offset, T end) in seconds.

- [x] Unit: fixtures with 3 algorithms agreeing, 2 agreeing, and none agreeing. Each one keeps or drops as expected at ±20 ms and ±0.05 mV.
- [x] Live: on full PTB-XL, report the retention rate per measurement and per diagnostic superclass. A superclass that drops below about 50% retention is flagged. That would bias the pool toward normal ECGs, and the bias belongs in the paper.
- [ ] Perf: skip, no perf surface.

**Change 3 notes (run 2026-11-25).**

- Output: `data/labels/measurements.parquet` (1,416,935 rows: 21,799 records × RR, PR, QRS, QT, QTc globally and P, R, S, T, ST amplitude per lead), `data/labels/retention.csv`, and `data/labels/fiducials/*.parquet` (38.2M points, 21,795 records with ECGDeli files). Build with `python -m ecgdata.labels`.
- Retention: no measure or superclass falls below 50%. PR has the largest gap: 92% of NORM records keep a PR value, against 71–77% of MI, STTC, CD, and HYP. The pool leans toward normal PR values, and the dataset card must say so.
- Agreement comes almost entirely from 12SL and Uni-G for intervals. ECGDeli's global intervals are the maximum across leads, about 100 ms longer, so it rarely agrees.
- QTc is computed by Bazett's formula from the agreed QT and RR. Only 12SL and Uni-G report a corrected QT, and each may use its own formula.
- Records with no P wave can agree on a P amplitude of 0 mV. Change 5 must not ask P-wave questions on such records.
- Fiducials: beats are anchored on R peaks. Features before the R peak join the next R peak, and features after it join the previous one. 97.3% of beats have no feature more than 20 ms out of time order. `consistent_beats` returns them, and grounding targets (change 7) must use only those beats.

```
/opsx:propose ptbxl-plus-agreed-labels
What & why: Derive trustworthy measurement labels from PTB-XL+ by keeping a value only when at least two of Uni-G, 12SL and ECGDeli agree within ±20 ms or ±0.05 mV (the scoring tolerance), and extract ECGDeli per-beat per-lead fiducial times. All perception answers and grounding targets come from this table, so label noise is filtered once at the source.
Done when: fixture tests for 3/2/0-agreeing cases pass, and a run on full PTB-XL writes the label table plus a retention report per measurement and per diagnostic superclass.
Depends on: ecg-data-contract.
```

---

## 4. `clean-render-with-mapping`

- [x] Depends on: 1, for the `render` block.
- [x] Files: `ecgdata/render.py`, `ecgdata/kit_driver.py`, `ecgdata/tests/test_render.py`.
- [x] Builds a wrapper that renders one PTB-XL record as a standard 12-lead page with ECG-Image-Kit, with no geometric distortion, and writes the per-panel mapping and an identity homography. Before writing it, read ECG-Image-Kit's lead-bbox and config output to see whether it already exposes panel geometry. If it does not, compute the geometry from its layout parameters.

- [x] Unit: a synthetic signal with spikes at known times. The mapped spike positions land on the dark pixels.
- [x] Live (trace-hit check): on 50 real records, map every 10th signal sample and check that at least 99% fall within 1.5 px of a trace-coloured pixel. Both thresholds are proposals. Save 5 overlays of mapped fiducials for a visual look.
- [ ] Perf: seconds per render on Colab CPU. This sets whether 50k samples are practical. Measure it, then decide. Not measured on Colab. Measured locally instead (WSL, one process, 20-core machine): 2.92 s per record median, after a one-time kit start of about 20 s.

**Change 4 notes (run 2026-11-25).**

- ECG-Image-Kit does expose panel geometry. With `--lead_bbox --store_config 2` it writes a JSON with each lead's name, `start_sample`, `end_sample`, and `plotted_pixels`, the pixel of every plotted sample. `render.py` fits each panel's `x0_px`, `px_per_s`, `baseline_y_px`, and `px_per_mv` from those pixels and the PTB-XL signal, and records the largest fit error.
- The kit runs in its own Python 3.10 environment through `kit_driver.py`, which loads the kit once and renders a list of jobs. Single-file runs in the kit never apply `--seed`, so the driver seeds `random`, NumPy, and imgaug before each job.
- Clean page: 2200×1700 px at 200 dpi, a 3×4 grid of 2.5 s panels plus a 10 s lead II rhythm strip, calibration pulse on, red grid. Panel order in `render.panels` follows the kit: rows bottom to top, with the rhythm strip last.
- Unit: the fit recovers a known mapping, and a synthetic 12-lead record with 1 mV spikes, rendered by the kit, has every mapped spike tip on a dark pixel and no point 0.5 mV off the trace on one.
- Live: 50 PTB-XL records (ecg_id 1 to 50). 100,000 of 100,000 mapped samples (every 10th) are within 1.5 px of a trace pixel. The largest fit error is 0.008 px, which is the kit's 2-decimal rounding of `plotted_pixels`. Every record has 196.85 px/s and 78.73 to 78.74 px/mV, as 25 mm/s and 10 mm/mV at 200 dpi predict. Five fiducial overlays are in `data/renders/clean_check/`, and R peaks, QRS onsets, and QRS offsets sit on the trace.
- At 2.9 s per record on one process, 25,000 renders take about 20 hours, or about 1 hour across 20 processes.

```
/opsx:propose clean-render-with-mapping
What & why: Wrap ECG-Image-Kit to render a PTB-XL record as an undistorted 12-lead page and log the exact per-panel signal-to-pixel mapping in the contract's render block. Pixel-exact grounding labels are only as good as this mapping, so it is proven on clean renders before any distortion is added.
Done when: on 50 real records at least 99% of mapped signal samples land within 1.5 px of a trace pixel, 5 fiducial overlays are saved for visual check, and seconds-per-render is measured.
Depends on: ecg-data-contract.
```

---

## 5. `perception-template-samples`

- [x] Depends on: 2, 3, 4.
- [x] Files: `ecgdata/templates.py`, `ecgdata/build.py`, `ecgdata/tests/test_templates.py`.
- [x] Builds templated questions for layout, count, rate, interval, amplitude, comparison, and diagnosis, from the label table and PTB-XL statements. Each record is rendered and written as contract samples. Comparison questions are generated at the clinical cutoffs (PR 120/200, QRS 120, QTc 450/460/500, ST 0.1 mV), and each one is tagged `near_cutoff` when the true value is within the scoring tolerance (20 ms or 0.05 mV) of its cutoff.

- [x] Unit: one template per task on a fixture record. The answer equals the label table value.
- [x] Live: generate from 200 train records. The validator passes on 100%. Report counts per task and the near-cutoff share.
- [ ] Perf: skip. Render cost was measured in change 4.

**Change 5 notes (run 2026-11-25).**

- Build: `python -m ecgdata.build --records 200 --out data/samples/perception_check`. It picks non-excluded records of the split with a seeded sample, renders them through change 4, writes `samples.jsonl` with images in `images/`, and validates the result against the split manifest.
- Live: 200 train records gave 3,082 samples, and the validator reports 0 issues (with `--manifest`, on WSL and on Windows). Per task: interval 940, comparison 751, layout 400, amplitude 400, diagnosis 200, rate 199, count 192.
- Near-cutoff share as first built: comparison 82%, interval 53%, amplitude 10%. One small box (40 ms) around the PR cutoffs covered 80 to 240 ms and tagged 98% of PR samples. **Narrowed on 2026-11-26, at the user's request,** to the scoring tolerance (20 ms or 0.05 mV). On the same 200 records the tag now covers 30% of PR, 30% of QRS, 56% of QTc, and 14% of ST samples. The pilot set was re-tagged (35 tags down to 11) without re-rendering, because tags do not affect which questions it picks. Its `samples.jsonl` hash changed.
- Comparison answers follow prevalence: "yes" is 54% for PR, 26% for QTc, 9% for QRS, and 2% for ST. Change 14 should balance yes and no when it builds the pools.
- Rules: values are rounded the way the answer text shows them (ms and bpm to integers, mV to 2 decimals), and near-cutoff and comparison use the rounded value. Comparison questions say "at least", which matches the SPEC rule that a value equal to the cutoff counts as above it, and each asks about the cutoff closest to the true value. QRS counts are kept only when ECGDeli's lead II R-peak count equals 12SL's QRS count (96% of records). P-wave amplitude is never asked when the agreed value is below 0.03 mV.

```
/opsx:propose perception-template-samples
What & why: Generate templated perception and diagnosis questions (layout, count, rate, interval, amplitude, cutoff comparison, diagnosis) whose answers come straight from the agreed label table, rendered and written as contract samples, with a near-cutoff tag. This is the first end-to-end path from signal to valid sample.
Done when: 100% of samples from 200 train records pass the validator, every task type is present, and per-task counts and near-cutoff share are reported.
Depends on: ptbxl-split-manifest, ptbxl-plus-agreed-labels, clean-render-with-mapping.
```

---

## 6. `pilot-question-set`

- [x] Depends on: 5.
- [x] Files: `ecgdata/pilot.py`, `contract/pilot/` (the frozen set, committed), and `contract/PILOT.md`.
- [x] Builds a frozen set of 100–200 questions from about 50 test-fold records, with every perception task present and clean renders only. This is the proposal's first milestone, and it gives the partner real data for zero-shot runs.

- [x] Live: validator passes. Every task has at least 10 questions. All records are in test folds and none are excluded. The set's sha256 is recorded in `PILOT.md`.
- [ ] Live: the partner runs one model on it end to end and gets a score table without editing the data. **Blocked: needs the training/eval partner.**
- [ ] Perf: skip, no perf surface.

**Change 6 notes (run 2026-11-25).**

- Build: `python -m ecgdata.pilot`. 175 questions, 25 per task, from 50 records. Validator: 0 issues with `--manifest`. Every record is in the test split and none is excluded. Hashes are in `contract/PILOT.md`.
- The frozen set is committed in `contract/pilot/` (19 MB, 50 PNGs), not in `data/pilot/`. `data/` is git-ignored, and the partner should only need to clone.
- Only 83 of 2,198 test records are not excluded, because ECGBench uses most of fold 10. The pilot uses 50 of them. Later test sets that also need non-excluded test records draw from the same 83.
- 20 of the 25 comparison answers are "no". `PILOT.md` gives that 80% baseline.

```
/opsx:propose pilot-question-set
What & why: Freeze 100–200 perception questions from ~50 PTB-XL test-fold records, covering every task type, as the zero-shot pilot set. It gives the partner real data to run Gemini, Qwen and PULSE on while grounding and distortion work continues.
Done when: the set passes the validator, has at least 10 questions per task, uses only non-excluded test-fold records, its hash is recorded, and the partner produces a score table from it unmodified.
Depends on: perception-template-samples.
```

---

## 7. `grounding-template-samples`

- [x] Depends on: 5.
- [x] Files: `ecgdata/grounding.py`, `ecgdata/build.py`, `ecgdata/tests/test_grounding.py`.
- [x] Builds four grounding tasks. Point-to-fiducial. Box-a-wave, with the box spanning the onset to the offset of the wave and the min to the max voltage over that span. Step-by-step measure, which outputs two points, then the boxes counted, then ms. Consistency pairs, the same question with and without pointing. Targets come from the fiducial times through the mapping.

- [x] Unit: a fixture with known fiducials. The target pixels equal the mapping output, and the step answer's box count times 40 ms equals the interval within half a box.
- [x] Live: validator passes, which includes rule 5, mapping consistency. Save overlays of targets for 20 random samples and look at them.
- [ ] Perf: skip, no perf surface.

**Change 7 notes (run 2026-11-25).**

- Build: `python -m ecgdata.build --records 100 --only grounding --overlays 20 --out data/samples/grounding_check`. Without `--only`, the builder writes perception and grounding samples together.
- Live: 100 train records gave 796 samples: point_fiducial 200, box_wave 197, localize_box 99, measure_steps 200 (100 step measurements and 100 pointed consistency members), and amplitude 100 (the plain consistency members). The validator reports 0 issues, including E04 (answer coordinates), E05 (mapping), and the manifest check. Twenty overlays are in `data/samples/grounding_check/overlays/`, and a tiled sheet of 8 is in `overlay_sheet.png`. Boxes enclose their waves, and points sit on R peaks, QRS onsets, and T-wave offsets.
- Targets come only from `consistent_beats` (change 3). A beat counts in a panel only when all 12 of its fiducials fall inside that panel's time window, and beats are numbered from 1 within the panel. Fiducial times are rounded to the nearest sample so that `signal_ref` and the pixel mapping agree exactly.
- Step measurements cover RR (two R peaks in the lead II rhythm strip), PR (P onset to QRS onset), and QRS (QRS onset to offset). The box count is rounded to half a small box. Consistency pairs ask for the R-wave amplitude from QRS onset to R peak, only where it is at least 0.2 mV, as a plain amplitude question and as a pointed `measure_steps` question in one group.
- These values come from one beat's fiducials, not from the agreed per-record table, because a question about one beat must be answered from that beat.

```
/opsx:propose grounding-template-samples
What & why: Generate point-to-fiducial, box-a-wave, step-by-step measurement and consistency samples whose pixel targets come from ECGDeli fiducials passed through the logged mapping. These are the tasks that force the model to show where it looked.
Done when: fixture tests show targets equal the mapping output and step answers are arithmetically consistent, all generated samples pass the validator including mapping consistency, and 20 random target overlays are saved for review.
Depends on: perception-template-samples.
```

---

## 8. `geometric-distortions-with-labels`

- [x] Depends on: 4.
- [x] Files: `ecgdata/render.py`, `ecgdata/tests/test_distort.py`.
- [x] Builds rotation and perspective applied as one homography to the image, with the same matrix written to `render.homography`, so labels move with the pixels. Non-geometric effects (paper colour, wrinkle and crease textures, handwriting) pass through unchanged. If any ECG-Image-Kit effect moves pixels in a way a homography cannot describe, this change either turns it off or bumps the contract to carry a displacement field. Decide after reading the kit's code, before building.

- [x] Unit: a known homography round-trips a point to within 0.1 px.
- [x] Live: the trace-hit check from change 4, re-run on 50 distorted renders, stays at or above 97% (proposed). Save 10 overlays.
- [x] Perf: skip, no perf surface.

**Change 8 notes (2026-11-25).**

- Decision, made after reading the kit's code: no kit effect warps pixels non-linearly. `--augment` with `-rot 0` adds only Gaussian noise and a colour-temperature change, because crop is forced to 0 when `--lead_bbox` is set. Wrinkles, creases, and handwriting are blended over the page without moving it. So the contract does not need a displacement field.
- The kit has no perspective warp, so `render.py` applies rotation (up to ±4°) and corner jitter (up to 3% of the page) itself, as one homography. It scales the result so the whole page stays inside the image, with a 2% margin, and fills the outside with a grey backdrop. The same matrix goes into `render.homography`.
- Kit effects used: noise fixed at 10, colour temperature, wrinkles and creases, handwritten text, and a random grid colour. Noise is fixed low so that noise pixels cannot pass as trace pixels in the trace-hit check.
- Unit: 5 random homographies round-trip 50 points each to within 0.1 px. A dot drawn on a page and warped lands within 0.5 px of where the matrix sends it, which confirms that Pillow's pixel convention matches the contract's. Random homographies keep all four page corners in view.
- Live (run 2026-11-27 on a Colab CPU session, because local runs were stopped for low memory): 50 distorted renders, 100,000 of 100,000 trace points within 1.5 px (100%). Max panel fit error 0.008 px. 10 overlays saved in `data/renders/distorted_check/`; fiducial markers sit on the waves on rotated, wrinkled pages.
- Negative control, because a perfect score needs one: shifting the mapping 3 px down drops the hit rate to 75.5%, and 20 px down to 64.5%. About 25% of a distorted page is dark (wrinkle shading and grid colour), so the check's floor on distorted pages is about 64%, not 0. The 97% bar still separates a correct mapping from one that is 3 px off, but on distorted pages the overlays carry more of the evidence than on clean ones.
- Colab sets `MPLBACKEND` to its notebook backend, which the kit's matplotlib cannot load, so `run_kit` now passes `MPLBACKEND=Agg`.
- Cost: the kit takes a median 13.9 s per distorted record (3 s clean), and a distorted PNG is 6.7 MB, because the noise makes PNG compress poorly. Change 14 has to plan storage around this.

```
/opsx:propose geometric-distortions-with-labels
What & why: Add rotation and perspective distortion as a single logged homography applied identically to image and labels, plus pixel-preserving effects (paper colour, wrinkle/crease texture, handwriting). This closes the "pixel labels drift after distortion" risk with a measured check instead of trust.
Done when: homography round-trip unit test passes and the trace-hit check on 50 distorted renders stays at or above 97%, with 10 overlays saved.
Depends on: clean-render-with-mapping.
```

---

## 9. `gemini-rephrase-and-filter`

- [x] Depends on: 5.
- [x] Files: `ecgdata/gemini.py`, `ecgdata/tests/test_filter.py`, `data/gemini_cache/` (generated).
- [x] Builds the Gemini rephrasings of each template and the reasoning chains conditioned on the true measurements. Calls are cached by input hash, so reruns cost nothing. The numeric filter rejects any output whose numbers, units, lead names, or beat numbers disagree with the sample. Spend is logged per call type.

- [x] Unit: the filter rejects a seeded set of corrupted outputs (wrong number, wrong unit, wrong lead, wrong beat) and accepts clean ones.
- [x] Live: run on 500 samples. Report the pass rate. Manually review 50 accepted outputs and record the error count in the change notes.
- [x] Perf: dollars per 1k samples per call type, checked against the $400 and $600 budget lines.

**Change 9 notes (2026-11-25, live run 2026-11-26).**

- Model: `gemini-3.8-flash`, the default in `gemini.py` (override with `GEMINI_MODEL`). `gemini-2.5-flash` is closed to new users. The key is read from `GEMINI_API_KEY` or from the git-ignored `.env`.
- Cache: each response is stored under `data/gemini_cache/<kind>/<sha256 of model, kind and prompt>.json`, so a rerun with the same prompt makes no call. Identical questions share one rephrasing, so 500 samples needed 74 rephrase calls.
- Filter for rephrasings: lead names, beat numbers (digits or ordinals), numbers with units, and bare numbers must match the template exactly.
- Filter for reasoning: if the question names leads, the reasoning may name only those (plus the answer lead for layout questions); a question that names no lead may be told which lead to read. Every number with a unit must be the answer, a true measurement passed to the prompt, a number in the question, a clinical cutoff, 60,000 ms, or a heart rate derived from a true RR interval (±1 bpm). Every small-box count (digits or words) must match one of those values within half a box. The answer value must appear with its unit.
- Prompt: the reasoning prompt passes only the measurements the question needs (the asked measure; RR for rate and count; none for layout; the global intervals for diagnosis), and asks for where to look and what to measure on the grid.
- Live, first prompt (all record measurements passed): 500/500 rephrasings and 485/500 reasoning texts passed. Manual review of 25 rephrasings and 25 reasoning texts: 0 wrong numbers, leads, units, or beats. But 9 of the 25 reasoning texts quoted the measurement list as if it were printed on the ECG ("from the recorded values of 158 ms, 108 ms, ..."), which teaches nothing about reading the image. The prompt was changed because of this.
- Live, final prompt: 500/500 rephrasings and 500/500 reasoning texts pass. The 1,000 accepted samples (`wording: gemini_rephrase` or with `reasoning`) pass the validator, including E08. Manual review of 25 more reasoning texts: 0 wrong numbers, leads, units, or box counts. One text called a QTc of 472 ms unremarkable on a NORM record, a clinical slip the filter cannot catch.
- Spend (introductory price, $0.75 and $3.75 per million input and output tokens, thinking included, until 2026-12-31): reasoning $2.95 per 1k samples, rephrasing $2.04 per 1k calls, about $0.30 per 1k samples after caching. At 50k samples that is about $150 for reasoning and $15 for rephrasing, under the $600 and $400 lines. Standard prices from 2027-01-01 are twice as high. This change spent $2.78 in all.
- Unit: 7 seeded corruptions (wrong beat, wrong lead, dropped beat, wrong number, wrong unit, invented measurement, missing answer) and a wrong small-box count are rejected. Clean rephrasings and reasoning pass, including the allowed cases above. A cached response is returned without a key.

```
/opsx:propose gemini-rephrase-and-filter
What & why: Use Gemini to rephrase templated questions and write reasoning chains conditioned on the true measurements, with an automatic filter that rejects any output whose numbers, units, leads or beats disagree with the sample, and a cache so reruns are free. Gemini adds variety but never decides a label.
Done when: the filter rejects every seeded corruption in tests, a 500-sample run reports pass rate and cost per 1k per call type, and a 50-sample manual review is recorded.
Depends on: perception-template-samples.
```

---

## 10. `ludb-pointing-test-set`

- [x] Depends on: 2, 4, 7.
- [x] Files: `ecgdata/ludb.py`, `ecgdata/tests/test_ludb.py`.
- [x] Builds LUDB signals rendered with the change 4 mapping, with pointing and box targets from the cardiologists' P/QRS/T boundaries. LUDB is test-only.

- [x] Unit: a LUDB annotation fixture maps to the expected target pixels.
- [x] Live: validator passes. Every sample has split `test`. Overlays for 10 records.
- [x] Perf: skip, no perf surface.

**Change 10 notes (run 2026-11-27 on Colab).**

- LUDB annotates each lead with `(`, wave, `)` triplets for `p`, `N` (QRS) and `t`. A panel is used only when the annotated span covers its whole time window, because LUDB annotates only the middle part of most records. A beat takes the P wave before its QRS and the T wave after it.
- Each record gives up to 4 point, 4 box and 2 localize samples. Questions name the beat and panel the same way as change 7.
- Live: 1,986 samples from 199 of the 200 records (point_fiducial 796, box_wave 793, localize_box 397). All are split `test`. Validator: 0 issues. 10 overlays in `data/samples/ludb_check/overlays/`; the two checked by eye (V3 P onset, aVR T offset) sit on the wave boundary.
- `GroundingContext.fiducials` is now optional, because LUDB has wave boundaries instead of a PTB-XL+ fiducial table.

```
/opsx:propose ludb-pointing-test-set
What & why: Render the 200 LUDB records with logged mapping and build pointing and box samples from cardiologist-marked wave boundaries. It tests where the model points against human experts rather than the algorithms it was trained on.
Done when: all samples pass the validator, all are split=test, and overlays for 10 records are saved.
Depends on: ptbxl-split-manifest, clean-render-with-mapping, grounding-template-samples.
```

---

## 11. `ecg-image-db-real-test-set`

- [x] Depends on: 2, 3.
- [x] Files: `ecgdata/real_images.py`. No unit box is planned for this change, so there is no test file.
- [x] Builds perception samples on real scans and photos from ECG-Image-Database, with `render: null` and no pixel targets. Answers come from the agreed labels when the source is PTB-XL. It also records which synthetic render each one pairs with, for the RQ4 comparison.

- [x] Live: validator passes. No record overlaps the training pool. Count per degradation type is reported.
- [ ] Perf: skip, no perf surface.

**Change 11 notes (run 2026-11-26).**

- Source: ECG-Image-Database on Kaggle (`physionet/ecg-image-database`), licensed CC BY-ND 4.0. Only its `D0` folder comes from PTB-XL, so only `D0` has agreed labels. `D0` is 21.45 GB for 977 records. The build uses a seeded sample of 200 records with all 10 image variants (2,000 images, 4.2 GB). `python -m ecgdata.real_images --fetch 200` downloads them into `data/raw/ecg-image-database/` with HTTP range requests, without the 33 GB zip, and skips files already present.
- Samples point at the original files and never copy, crop, or edit them, because the licence forbids derivatives. `image.path` is a relative path into `data/raw/`.
- Degradation type is a tag such as `degradation:scan_color`, from the variant number in the paper's Table 1: 02 digital PNG, 04 colour scan, 05 grayscale scan, 06 phone photo, 07 photo of a monitor, 10 phone photo after stains, 11 phone photo after mold, 12 colour scan after mold, 13 grayscale scan after mold, 15 green-grid PNG.
- Live: 26,580 samples from 200 records, 2,658 per degradation type. Per task: interval 9,270, comparison 7,480, amplitude 4,000, diagnosis 2,000, rate 1,960, count 1,870. Validator: 0 issues. Records in the training pool: 0. Every `D0` record is excluded from training in the split manifest, and so is every other record of the same patient.
- Layout questions are not asked, because a real image has no render block to confirm the layout.
- Pairing for the RQ4 comparison is in `pairs.csv`, next to `samples.jsonl`, which maps each real sample to the sample id the same template gets on the clean synthetic render of the same record (`ptbxl_<record>__s<record>__<template>`). The format needs no new field. Change 14 must build those synthetic counterparts for the 200 records.
- Rework (2026-11-27): 168 of the first 200 records were in train folds. Their synthetic counterparts would have had to say `split: train` for records the manifest excludes from training, which E07 rejects. The set now uses only the 110 `D0` records in the test fold (1,100 images, fetched on Colab). Each perception template also draws from its own random stream, so a real image and its synthetic render pick the same amplitude and ST leads even though only the render gets a layout question. Live: 14,700 samples from 110 records, 1,470 per degradation type (count 1,060, rate 1,090, interval 5,120, amplitude 2,200, comparison 4,130, diagnosis 1,100). Validator: 0 issues. Records in the training pool: 0. This supersedes the 200-record run above.

```
/opsx:propose ecg-image-db-real-test-set
What & why: Build perception samples on real scanned and photographed ECGs from ECG-Image-Database, with labels from the agreed table and no pixel targets, linked to their synthetic counterparts. This is the RQ4 test of whether synthetic gains survive real images.
Done when: all samples pass the validator, zero records overlap the training pool per the split manifest, and counts per degradation type are reported.
Depends on: ptbxl-split-manifest, ptbxl-plus-agreed-labels.
```

---

## 12. `counterfactual-pairs`

- [x] Depends on: 3, 7, 8.
- [x] Files: `ecgdata/counterfactual.py`, `ecgdata/tests/test_counterfactual.py`.
- [x] Builds single-lead signal edits, such as PR lengthened by 60 ms in lead II or ST raised in one precordial lead. Each edit is rendered with the same seed and the same homography as its original. Control pairs edit a lead the question does not ask about.

- [x] Unit: the edit changes only the target lead's samples, and the expected answer shifts by the edit size.
- [x] Live: pixel difference between the original and edited images is confined to the edited lead's panel bbox (more than 99% of changed pixels, proposed). Validator passes, and `pair_id` links each pair.
- [x] Perf: skip, no perf surface.

**Change 12 notes (run 2026-11-27 on Colab).**

- Edits work on a copy of the WFDB record in which only one lead's samples change; the other leads are byte-identical. Each copy is rendered with the original's seed, so it gets the same homography and kit effects.
- PR edit: in every beat of lead II, the P wave moves 60 ms earlier unchanged. The PR segment stretches and the preceding TP segment shrinks, so each beat's PR grows by exactly 60 ms. A lead is skipped if any beat lacks P or T fiducials or the TP segment would fall under 40 ms. ST edit: a 0.2 mV plateau from the J point to the T onset, with a 20 ms raised-cosine ramp before J and a taper to the T offset. The PR segment does not move.
- Questions: "What is the PR interval in lead II?" (original value: median lead-II PR from ECGDeli) and "What is the ST level at the J point in lead Vn?" (original value: the agreed label). The control edits another lead with the same edit, so its answer stays the original value.
- The kit's handwritten text depends on a job's position inside a kit process: the same words come out with different strokes. Resetting and seeding TensorFlow per job did not change this. So each edit kind renders its originals in the same batch layout as its edited and control copies.
- Distorted renders are now JPEG at quality 90 (decided with the user on 2026-11-27; a distorted PNG is 6.7 MB, the JPEG is 1.75 MB). The spec's `image.path` line says so. The trace-hit check on 20 JPEG renders stays at 100%. The lead region margin is 8 px, one JPEG block.
- Live: 339 samples in 113 groups from 89 of 100 test-fold records (24 PR, 89 ST), all split `test`, 0 validator issues. 100% of changed pixels fall inside the edited lead's panels for all 226 pairs (edited and control). Diff images in `data/samples/counterfactual_check/diffs/`.
- Kit renders can now run in parallel: `ECG_KIT_WORKERS` sets the number of kit processes (default 1). Each kit process runs in its own temp folder of links to the kit, because the kit writes `HandwrittenText.png` into its working folder.

```
/opsx:propose counterfactual-pairs
What & why: Generate test pairs that differ by one edit in one lead (e.g. PR +60 ms in lead II), rendered with identical seed and distortion, plus control pairs edited in an unasked lead. This is the direct test of whether a model's answer follows the image detail.
Done when: unit tests show only the target lead changes and the expected answer shifts by the edit size, image diffs fall inside the edited panel for over 99% of changed pixels, and all pairs pass the validator with linked pair_ids.
Depends on: ptbxl-plus-agreed-labels, grounding-template-samples, geometric-distortions-with-labels.
```

---

## 13. `lead-crop-variants`

- [x] Depends on: 7, 8.
- [x] Files: `ecgdata/crops.py`, `ecgdata/tests/test_crops.py`.
- [x] Builds per-lead crops and higher-resolution variants of existing samples for the resolution comparison. Targets are shifted into crop pixels and `answer.text` is regenerated from them.

- [x] Unit: a target maps from the full page to the crop and back unchanged.
- [x] Live: validator passes on 1k crop samples, and crop overlays look right.
- [x] Perf: skip, no perf surface.

**Change 13 notes (run 2026-11-27 on Colab).**

- A crop is one more homography: the crop offset times the scale times the page homography. So targets, `signal_ref`, `render` and the E05 mapping all stay consistent, and `answer.text` is rebuilt from the moved targets. The crop covers the panel's time window and ±1.8 mV around its baseline, plus 10 px.
- Two variants per source sample: `variant:crop` (native pixels) and `variant:crop_x2` (doubled with bicubic resampling). Crop variants drop `group` and `reasoning`. A source is skipped if a target would fall outside its crop.
- `python -m ecgdata.build --distort` builds samples on distorted renders, with sample ids marked `_d`.
- Live: 986 crop samples from 500 distorted grounding samples (100 train records), 0 validator issues. 10 overlays in `data/samples/crops_check/overlays/`; the two checked by eye (RR steps on the rhythm strip, first T wave in lead I at 2x) sit on the right waves.

```
/opsx:propose lead-crop-variants
What & why: Derive per-lead crops and higher-pixel-budget variants from existing samples, shifting pixel targets and regenerating the answer text, for the resolution comparison in Methods. Canonical pixel targets from the contract make this a coordinate shift rather than a relabel.
Done when: round-trip unit test passes and 1k crop samples pass the validator with overlays saved.
Depends on: grounding-template-samples, geometric-distortions-with-labels.
```

---

## 14. `training-pools-freeze`

- [x] Depends on: 5–13.
- [x] Files: `ecgdata/pools.py`, `ecgdata/tests/test_pools.py`, `contract/DATASET_CARD.md`.
- [x] Builds the full train, val, and test pools: a perception pool, a diagnosis pool, and the test sets, each with counts per task and split, a sha256 per file, and the generator commit. The partner composes the three training arms from the pools at a fixed budget (decided).

- [x] Live: validator passes on everything. The split manifest leakage check is re-run on the final pools. The dataset card lists counts, retention, exclusions, Gemini spend, and hashes.
- [x] Perf: total build time and Gemini spend against budget.

**Change 14 notes (run 2026-11-28 to 2026-11-29).**

- Build: `python -m ecgdata.pools build --dest <Drive folder>` renders 79 shards of 400 records on Colab (8 kit workers) and archives each finished shard to Drive, so a lost session costs at most one shard. `restore` unpacks the archives and `build --skip FILE` builds only the shards missing from Drive. Two sessions ended mid-build (one ended by Colab with no logged reason, one idle after its build finished); 12 shards were rebuilt. Render time 18.05 h in all.
- Pools: train 543,550 perception, 24,368 diagnosis, 38,989 Gemini; val 70,982, 3,183, 3,898; test 71,356 and 3,198. Test sets: LUDB 1,985, counterfactual 339, real 14,700, crops 980. Validator: 0 issues on every file with `--manifest`. Patients in more than one split: 0. All 14,700 real-image pairs name a sample in the test pool.
- The first check found 18 E03 issues in 15 samples: points or boxes below the page on records with very deep waves (−2.4 to −6.8 mV) in the bottom row. The generator now skips targets off the page, and `merge` drops the 15 rendered samples instead of re-rendering 79 shards.
- LUDB counted a beat when its QRS was inside the panel, PTB-XL only when all its fiducials were. The user's image review found an edge beat that the two rules treat differently. LUDB now uses the PTB-XL rule, the SPEC defines a complete beat, and the LUDB set was rebuilt (1,986 to 1,985 samples).
- Gemini: 20,000 train and 2,000 val samples, $32.15 (total $34.93 with change 9, under the $75 cap). Every rephrasing passed. 94.9% of reasoning texts passed in both splits. Seven variants of consistency-pair members kept a group with one member (E09). Variants now carry no group.
- Comparison yes/no is not balanced in the pools, which departs from the change 5 note. The card first advised balanced sampling per template and balanced accuracy. That advice was wrong: see the corrections below.
- Image review by the user: the user finished a review of the folders in `data/review/` and reported no problems. It covered the LUDB set from before the beat rule changed. The current LUDB set still needs a review.
- Corrections (2026-12-01): (1) the beat rule skips whole visible QRS complexes at panel edges in 16.3% of short PTB-XL panels and 14.5% of LUDB panels, and the LUDB change above made LUDB worse. The drop from 1,986 to 1,985 samples was never traced to one beat. (2) `comparison` picks the cutoff nearest the true value, which gives the answer away (93% accuracy from the question alone), and `layout` has one answer per question. (3) The frozen files are unchanged because the training results are tied to their hashes. The card lists these as known issues.
- Delivered on Drive in `ecg-vlm-grounding/`: `pools_shards/` (79 archives) and `pools/` (merged files, `stats.json`, `test_sets.tar`).

```
/opsx:propose training-pools-freeze
What & why: Build and freeze the full perception, diagnosis and test pools with per-task/split counts, file hashes and the generator commit, documented in a dataset card. Training arms and evaluation then run against one fixed, auditable dataset.
Done when: every file passes the validator, the leakage check re-run on final pools shows zero overlap, and the dataset card reports counts, retention, exclusions, spend and hashes.
Depends on: all prior changes.
```

---

## Decisions (confirmed 2026-11-25)

1. **Ownership.** Data prep owns the counterfactual pairs (12) and the LUDB and ECG-Image-Database test sets (10, 11), because they need the render pipeline.
2. **Agreement tolerance** for change 3 is ±20 ms and ±0.05 mV, the same as the scoring tolerance.
3. **Arm composition.** Data prep delivers pools (change 14). The training/eval partner composes the three arms at a fixed budget.
4. **Example images in change 1.** The examples share one placeholder PNG. The validator checks geometry, not image content.

## What stays unproven until run

- Whether ECG-Image-Kit exposes panel geometry and whether any of its effects warp pixels non-linearly. Changes 4 and 8 settle it.
- Which PTB-XL records ECGBench uses. Change 2 settles it from the published files.
- Every numeric threshold above (99%, 97%, 1.5 px, 50% retention). Each is a proposal to revisit after the first real run.
