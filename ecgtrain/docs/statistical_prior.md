# Question-Only Statistical Priors

WaveGround evaluates three distinct image-free, train-only statistical prior comparators to quantify shortcut accuracy and label-prevalence baselines. Exact replay of the archived primary prior and refitting from source manifests are intentionally distinguished below.

---

## 1. Primary Perception Question-Only Prior (Archived Replay vs. Refitting)

### Provenance and Fit Summary
The primary perception statistical prior (`statistical_priors.json`) was fit solely on the full PTB-XL training perception pool (`543,550` rows; manifest SHA-256 `adfe68b3c8641240c3c52e043bd050ad9b91ad65fa694122ea92d72988242e00`). Filtering retained **`494,879`** training questions across the 9 benchmark tasks, excluding `48,659` `measure_steps` rows outside the nine-task benchmark and `12` unparseable spatial references (`6` per box task):

| Task | Retained Training Questions | Distinct Fitted Question Keys |
| --- | ---: | ---: |
| `layout` | 48,736 | 13 |
| `count` | 23,290 | 1 |
| `rate` | 24,126 | 1 |
| `interval` | 113,817 | 5 |
| `amplitude` | 73,092 | 123 |
| `comparison` | 91,175 | 18 |
| `point_fiducial` | 48,722 | 498 |
| `box_wave` | 48,235 | 231 |
| `localize_box` | 23,686 | 39 |
| **Total** | **494,879** | **929** |

### Grouping Key, Aggregation, and Historical Driver Limitation
- **Lookup key:** Each of the 929 fitted entries maps `(task, normalized_question_text)` (outer whitespace stripped, lowercased) to a typed structured prediction. No image, patient ID, test answer, or template ID is consulted at evaluation time.
- **Exact lookup on locked test:** All `900/900` locked perception test questions matched an exact two-part key in the archived `statistical_priors.json`, and all `900/900` structured predictions matched the archived test prediction log (`statistical_prior_test.jsonl`). No task-level or global fallback entry exists in the fitted file or contributed to any reported result.
- **Unrecovered historical serialization driver:** While `ecgtrain/baselines.py` (`fit_priors`) documents the aggregation conventions (mode for labels and `count`, median for continuous numbers, coordinate-wise median for points/boxes), its earlier nonspatial grouping keyed by `(task, measure, template_id)` rather than `(task, normalized_question_text)`. The original final serialization script that produced the archived `statistical_priors.json` was not recovered. `ecgtrain/eval_baselines.py` reconstructs the full-pool `(task, normalized_question_text)` refit, but the refit has not been independently verified to match the historical fitted object byte-for-byte. Exact historical tie-breaking and unseen-prompt fallback behavior remain unverified. Exact reproduction of the paper's primary prior row therefore uses archived replay of `statistical_priors.json` and `statistical_prior_test.jsonl`.

### Exact Archived Replay Verification
Using [`ecgtrain/evidence/statistical_priors.json`](../evidence/statistical_priors.json) alongside local copies of the locked `test.jsonl` and archived `statistical_prior_test.jsonl`, exact 900/900 replay can be verified directly without refitting. Set `fit_path`, `test_manifest` and `saved_predictions` to those paths before running the following snippet:

```python
import json
from pathlib import Path

fit = json.loads(Path(fit_path).read_text())
lookup = {tuple(x["key"]): x["prediction"] for x in fit["priors"]}
with open(test_manifest) as f:
    test = {r["sample_id"]: r for r in map(json.loads, f)}
with open(saved_predictions) as f:
    preds = list(map(json.loads, f))

assert len(preds) == len(test) == 900
assert {p["sample_id"] for p in preds} == set(test)
for p in preds:
    s = test[p["sample_id"]]
    assert lookup[(s["task"], s["question"]["text"].strip().lower())] == p["parsed"]
```

---

## 2. Physical-Image Robustness Reconstructed Prior

For the 10-variant and 8-physical-variant robustness analyses (`count`, `rate`, `interval`, `amplitude`, `comparison`), a separate image-free lookup prior was fit on the locked **100,000-row** perception training manifest (`09e0bb6c...`) using the same `(task, question.strip().lower())` key:

- **Aggregation:** Most common training value for `count` and `comparison`; training median for `rate`, `interval`, and `amplitude`. Missing keys return `None` (zero utility).
- **Split isolation & coverage:** Training and evaluation patients were verified disjoint (`108` test patients). All `1,360` unique clean questions hit an exact key, and the same image-free prediction was applied across every degraded variant of each clean question.
- **Distinction from primary prior:** Because this comparator was fit on the 100,000-row locked training manifest rather than the full 543,550-row training pool, it agreed exactly with `370/500` corresponding historical primary prior predictions across those five tasks. In [`ecgtrain/evidence/numerical_results.csv`](../evidence/numerical_results.csv), this comparator is labeled `H4 reconstructed lookup` (`prior`, referring to the Hypothesis 4 physical-image robustness analysis) and should not be conflated with the full-pool primary prior.

---

## 3. Diagnosis Train-Only Priors

`ecgtrain/eval_diagnosis.py` (`fit_prior`) fits two constant train-only baselines exclusively on the locked `16,000`-row diagnosis training manifest (`4357d74b...`), validating all reference label sets and enforcing zero patient or record overlap with validation/test splits:

| Prior Mode | Selection Rule (Train-Only) | Constant Emitted Prediction | Test Micro-F1 [95% CI] | Test Supported Macro-F1 [95% CI] |
| --- | --- | --- | --- | --- |
| **`modal-set`** (reported in paper Table 3) | Most frequent complete training label set (lexicographic tie-break) | `NORM, SR` | `0.497 [0.472, 0.523]` | `0.023 [0.023, 0.025]` |
| **`marginal-top-k`** (supporting baseline) | Top `k = max(1, floor(mean_cardinality + 0.5))` labels by marginal training frequency (lexicographic tie-break) | `ABQRS, NORM, SR` | `0.467 [0.447, 0.488]` | `0.027 [0.027, 0.030]` |
