# Evaluation Protocol, Checkpoint Selection, and Scoring Policies

This document specifies the locked evaluation protocol implemented in `ecgtrain/_eval_shared.py`, `ecgtrain/eval_checkpoint.py`, `ecgtrain/eval_diagnosis.py`, `ecgtrain/mvp.py`, `ecgtrain/eval_shuffle.py`, and `ecgtrain/eval_external.py`. For CLI invocations, see `ecgtrain/README.md`.

---

## 1. Split Isolation and Integrity Guarantees

Both primary evaluators (`eval_checkpoint.py` for 9-task perception and `eval_diagnosis.py` for 71-label diagnosis) enforce strict split separation and tamper detection before loading model weights:
- **Default to validation:** Both modules default to `--split val` (180 examples: 20 per task for perception, 180 for diagnosis). Test evaluation requires explicit `--split test` (900 examples: 100 per task for perception, 900 for diagnosis).
- **Single-manifest access:** Only the requested split manifest is opened (except diagnosis priors, which also open the locked 16,000-row diagnosis training manifest and verify zero patient or record overlap with the evaluation split).
- **Cryptographic and schema checks:** Every run verifies the manifest SHA-256 digest against both the hardcoded code pin (`_eval_shared.HASHES`) and `audit.json`, plus exact row count, unique `sample_id`s, exact task allocation, `contract_version == 2`, `dataset == "ptbxl"`, declared split, and PTB-XL stratification fold (`1–8` train, `9` val, `10` test). Model runs also verify the SHA-256 hash of every referenced ECG image file.
- **Pinned offline inference:** Qwen evaluations enforce `Qwen/Qwen3.5-4B` at commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, `local_files_only=True`, BFloat16 on CUDA, `optimize_vision` first-forward equivalence (`relative error < 0.01`, `cosine similarity > 0.999`), greedy decoding (`do_sample=False`), thinking disabled, and `max_new_tokens = 128`. Special tokens are stripped and outer whitespace is trimmed; empty or length-limited outputs are retained, logged (`hit_token_limit`), and scored under the same rules as all other completions. Evaluation requires assertions to remain enabled (do not use Python `-O`).

---

## 2. Checkpoint Selection Protocol

Validation selection is frozen before held-out testing:
1. **Candidate shortlisting:** For a finished training run (`--run`), `_eval_shared.shortlist` selects the two distinct lowest periodic validation-loss steps from `val_log.jsonl` (ties favor earlier steps) plus the final completed step from `summary.json`, deduplicated. Custom candidate lists can be supplied via repeated `--adapter` flags during validation; changing the candidate list requires a new output directory.
2. **Perception selection metric (`eval_checkpoint.py`):** Evaluates all 180 validation questions, computes per-task mean unitless utility in `[0, 1]`, and takes the unweighted mean across all 9 tasks. Missing, unparseable, or wrong-type outputs receive `0.0`.
3. **Diagnosis selection metric (`eval_diagnosis.py`):** Maximizes 71-label micro-F1 on all 180 validation questions under strict whole-response parsing (matching the primary selection metric of the ResNet-50 baseline).
4. **Tie-breaking and receipt locking:** Candidates are ranked by descending `selection_score`, then descending `format_validity`, then earlier training step (when present in `state.json`), then lexicographic canonical path. Validation writes `selection.json` recording the validation cohort hash, candidate scores, and winning adapter identity (`weights_sha256`, `config_sha256`, and `state.json` metadata when present).
5. **Held-out test gating:** On `--split test`, fine-tuned adapters cannot be passed directly via `--run` or `--adapter`. The evaluator accepts only `--selected <selection.json>`, re-verifying the family, validation cohort hash, winning ranking, and current on-disk adapter hashes both before and during model loading. Pretrained and prior baselines have fixed parameters and may be evaluated directly on `--split test`.

### Perception Validation Selection Utilities

| Perception Task | Selection Utility (Scaled to `[0, 1]`) |
| --- | --- |
| `count`, `layout` | Exact match accuracy over all questions |
| `comparison` | Mean recall across represented `yes`/`no` reference classes (invalid predictions count as misses) |
| `interval`, `amplitude` | Within-tolerance accuracy (`±20 ms` for interval, `±0.05 mV` for amplitude, boundary inclusive) |
| `rate` | `1 / (1 + abs_error_bpm / 10)` |
| `box_wave`, `localize_box` | Mean Intersection over Union (IoU) for the requested box type (`0.0` if wrong shape or invalid) |
| `point_fiducial` | `1 / (1 + center_error_px / (0.01 × image_diagonal_px))` |

*Note:* The selection utilities above are optimization conventions for checkpoint ranking and do not define clinical acceptability thresholds. In `mvp.score`, wrong-type spatial predictions (e.g., returning a point for a box task) retain `center_error_px` for diagnostic continuity with zero-shot baselines, but receive `format_valid = False` and zero selection utility.

---

## 3. Primary Perception, Spatial, and Diagnosis Scoring Policies

### Nine-Task Perception (`ecgtrain/mvp.py`)
- **Reference-independent parsing:** Parsers never consult ground-truth answers. Numeric tasks read the final line (rejecting ambiguous lines with extra numbers); spatial tasks parse a single `0–1000` normalized `point_2d` or `bbox_2d` JSON object.
- **Invalid outputs and denominators:** Invalid predictions count as failures on accuracy/exact/within-tolerance metrics and score `0.0` IoU on box tasks, remaining in the denominator. Continuous errors use defined responses only; paired continuous-error contrasts require jointly defined values. A parseable wrong-kind spatial geometry may still contribute its center to distance, timing or voltage error under the production scorer, but has zero selection utility.
- **Fiducial conversion:** Point predictions are mapped from `0–1000` model units to image pixels, inverted through the panel render homography to undistorted page coordinates, and converted to milliseconds (`timing_error_ms`) and millivolts (`voltage_error_mv`) using the target panel's `px_per_s` and `px_per_mv`.
- **Beat-agreement spatial subset:** Because automated beat numbering excludes edge-truncated beats whose waves do not lie fully inside a panel, primary spatial evaluation in the paper restricts the 300 test spatial questions to the **227/300** questions where automated beat numbering agrees with a visual beat count (`70` `localize_box`, `82` `box_wave`, `75` `point_fiducial`). Both beat-agreement (`agree`) and full-300 (`full`) estimates are retained in [`ecgtrain/evidence/numerical_results.csv`](../evidence/numerical_results.csv).

### 71-Label Diagnosis (`ecgtrain/eval_diagnosis.py`)
- **Prompt:** Appends `"Return only a comma-separated list of PTB-XL SCP statement codes. Do not include explanations."` after two newlines to the question text (`train_diagnosis.diagnosis_prompt`).
- **Strict whole-response parser (`strict_whole_response_v1`):** Accepts one or more exact, case-sensitive comma-delimited codes from the frozen 71-code PTB-XL SCP vocabulary (preserving punctuation in `PRC(S)`, `LAO/LAE`, `ISC_`, etc., with optional spaces/tabs around fields). Rejects empty responses, empty fields, duplicates, unknown codes, newlines, prose, and alternative delimiters without substring extraction.
- **Invalid response scoring:** Any invalid response receives an **empty scored label set** (`scored_labels = []`). All ground-truth labels count as false negatives, exact label-set accuracy and sample Jaccard are `0.0`, and the example remains in all denominators. Because invalid responses emit no false positives, micro-precision must be interpreted alongside micro-recall and `format_validity`. Raw text, recognized labels, duplicate tokens, unknown code-shaped tokens, and rejection reasons are preserved for auditing.
- **Aggregates:** Micro precision/recall/F1 pool TP/FP/FN across all 71 labels. Macro-F1 is computed both across all 71 codes (`macro_f1_all_71`) and across codes with positive test support (`macro_f1_supported`, reported in the paper; 64 supported codes on test, with support recomputed within each bootstrap draw). Sample Jaccard averages per-example `|pred ∩ ref| / |pred ∪ ref|`. No continuous probabilities or AUROC/AUPRC are inferred from text outputs; continuous curve metrics apply only to the ResNet-50 baseline.

---

## 4. Controls, External Suites, and Statistical Inference

- **Shuffled-image controls (`eval_image_control.py`, `eval_shuffle.py`):** Evaluates the 6 nonspatial test tasks (`600` questions, 100/task) by pairing each question with a patient- and image-disjoint donor image from the same task using a frozen seed-42 permutation (`DONOR_SHA = bd3489b1...`). Fine-tuned arms verify donor membership, prompts, image hashes and the selected adapter weight hash before inference. The original donor-reference digest is checked in statistical analysis.
- **Waveform-edit counterfactuals (`eval_external.py`):** Evaluates `113` complete three-member triplets (`339` questions across 89 test records / 87 patients): `original`, `edited` (PR prolongation or ST elevation), and `control` (same edit applied to a non-target lead). Joint success requires all three predictions within tolerance, `sign(edited − original) == sign(reference_delta)`, and `|control − original| <= tolerance`.
- **External LUDB and per-lead crops (`eval_external.py`):** Evaluates eligible supported/parseable rows (`1,982/1,985` LUDB rows after excluding 3 unparseable box references; `714/980` crop rows = `357` native/2× pairs after excluding 266 unsupported `measure_steps` rows).
- **Physical / degraded ECG robustness (`eval_external.py`):** Evaluates `13,600` perception questions (`10` conditions: 2 digital and 8 physical, each with `1,360` clean questions across 110 records / 108 patients; `1,100` diagnosis rows excluded). Physical-image retention averages the 4 non-comparison measurement utilities (`count`, `rate`, `interval`, `amplitude`; `947` clean questions × `8` physical variants = `7,576` pairs) and computes the ratio of physical gain to clean gain over pretrained Qwen.
- **Uncertainty quantification:** Unadjusted 95% percentile confidence intervals use `5,000` nonparametric cluster-bootstrap draws (`seed = 42`) resampled by patient for the reported internal, diagnostic, counterfactual and physical-image analyses, or by record for the reported LUDB and crop-resolution analyses. Paired contrasts synchronize cluster draws and are conditional on the evaluated checkpoints. Historical sensitivity tables may use other cluster units; see [`ecgtrain/evidence/README.md`](../evidence/README.md).

---

## 5. Crash-Safe Outputs and Resumption

Locked evaluator outputs follow `OUT/FAMILY/SPLIT/CANDIDATE/`, guarded by a POSIX advisory lock (`.evaluation.lock`) and atomic hard-link publication:

| File | Contents |
| --- | --- |
| `plan.json` | Split-level candidate/baseline list locked before generation |
| `config.json` | Split, cohort hash, adapter identity, generation settings, software versions, and source-file SHA-256 digests |
| `raw_parts/NNNN.json` | Per-example atomic commit containing prediction, sample hash, image hash, prompt, and run hash |
| `raw.jsonl` | Complete ordered raw responses and generation telemetry |
| `scored.jsonl` | Raw rows augmented with structured references, parsed outputs, and per-example scores |
| `metrics.json` | Full-cohort aggregates and selection score |
| `summary.csv` | Perception task/measure summary table |

Re-running an identical command verifies all committed `raw_parts/NNNN.json` entries before loading the model, ignores any torn `.pending-*` temporary files, and generates only remaining rows. Any change in prompt, sample, adapter, or code fingerprint requires a fresh output directory.
