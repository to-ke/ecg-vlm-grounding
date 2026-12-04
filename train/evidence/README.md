# Numerical evidence

`cohort_counts.csv` and `numerical_results.csv` are frozen historical aggregate ledgers. They contain evaluated populations, checkpoint exposures, point estimates, confidence intervals and source identifiers. The `report_priority` column is a historical prioritization, not an exhaustive index of paper results. Do not filter on `report` alone when checking coverage. The ledgers retain original values and source keys.

`counterfactual_response_decomposition.csv` and `counterfactual_target_control.csv` supplement the ledgers with later archived counterfactual calculations used in the final report. These are original aggregate CSV exports, not reconstructed predictions or evidence of a new statistical replay. Their source names are `sources/CX2_01_Response_Decomposition.csv` and `sources/CX2_02_Target_vs_Control.csv` in the original paper-assets archive.

## Model labels

| Evidence label | Paper name |
| --- | --- |
| `grounding` | Grounding |
| `perception` | PO-B (equal budget) |
| `exposure` | PO-E (equal nonspatial exposure) |
| `grounding_4104`, `perception_4104` | Fixed-step comparison |
| `qwen_original`, `qwen_pretrained`, `pretrained` | Pretrained Qwen |
| `gemini` | Gemini Flash |
| `statistical_prior` | Archived primary perception prior |
| `prior` in H4 | Separately reconstructed robustness prior |
| `resnet50` | Image-only ResNet-50 |
| `diagnosis_only` | Diagnosis-only Qwen adapter |
| `modal-set` | Training-only most frequent diagnosis label-set prior |
| `marginal-top-k` | Training-only marginal-frequency diagnosis prior |
| `grounding_transfer`, `perception_transfer` | Grounding and PO-B diagnosis transfer |

## Historical source keys

The source identifiers below refer to members of the original research archives, not paths expected in the public checkout. The archive index and original file fingerprints are retained privately pending artifact-access arrangements.

| Prefix | Source family |
| --- | --- |
| W/ | Statistical analysis workspace, including beat-agreement and extension layers |
| F/ | Frozen production capture |
| H/ | Physical-image robustness analysis |
| G/ | Independent numerical verification archives |

In `cohort_counts.csv`, "see consumed examples in 02" refers to the original configuration record now included in [training configurations](../docs/training_configs.md). The historical 1F and 1G identifiers in scoring policies D1 and R1 denote archived independent verification runs.

For the selected-checkpoint interval tolerance contrast (PO-B minus Grounding), the archived estimate is +8 percentage points with a 95% interval of [−1.98, +18.0] percentage points. Preserve the negative lower bound when interpreting the ledger.

## Scoring-policy legend

All intervals are pointwise 95% percentile intervals with 5,000 cluster resamples and seed 42 unless explicitly marked one-sided. Arms in a paired contrast share the resampled clusters. Uncertainty is conditional on these trained checkpoints and evaluation cohorts. For continuous errors, n_scored can be smaller than unit_count. n_clusters commonly counts clusters before metric-specific missingness. Defined bootstrap draws are retained when the table records them. For class-specific metrics and balanced accuracy, missing class support can make intervals undefined. Distinguish difference-of-gaps and ratio-of-gains from raw accuracy differences.

| Code | Denominator, metric and comparison rules |
|---|---|
| P1 | Full primary = 100 questions per task. Beat agreement filters 300 spatial questions to 227 from 207 patients. Only status agree qualifies. Differ means an earlier complete visible wave/beat changes numbering, ambiguous depends on a partial wave/beat, unresolved means no matching annotation within 6 ms. Hold membership constant across arms. Full-cohort spatial rows and fixed checkpoints are sensitivity analyses. Missing numeric answers fail accuracy. Continuous errors require defined values on each side. Count exact and within-one, rate MAE in bpm, intervals within ±20 ms, amplitudes within ±0.05 mV, comparison yes/no and layout exact match. Balanced comparison accuracy averages recall in the two reference classes. Spatial valid means parseable coordinates, format_valid means the requested geometry. A missing or wrong-kind box scores zero IoU. A parseable wrong-kind geometry can contribute its center to distance or timing/voltage error. Conditional panel rows require both arms to select the correct panel. Pixel center distance, timing in ms and voltage in mV have different units. |
| P2 | Selection utility is defined in `../docs/evaluation.md`. The spatial composite equally weights the two box means and the scaled point utility. For W/beat_agreement/tables/checkpoint_composites.csv the bootstrap synchronizes draws over all 697 full or 660 filtered evaluation patients, with 274 or 207 spatial contributors. Filtered overall_9 uses 600 nonspatial plus 227 spatial questions and weights the nine tasks equally. W/extension/tables/composites.csv uses its own contributing-patient bootstrap. |
| S1 | Fixed donor assignment for 600 nonspatial questions from 512 recipient patients. Each question/reference stays with the recipient; reassigned image supplies the visual input. Correct minus shuffled is a signed raw metric difference. A negative MAE difference indicates more error after shuffling. Interaction = (correct − shuffled) for model minus comparator on matching IDs. |
| D1 | All 900 diagnosis questions, 775 patients. Strict case-sensitive comma-delimited vocabulary parser. Unknown/duplicate/malformed tokens or empty response yield an empty predicted set, and the sample stays in the denominator. Micro-F1 pools decisions; supported macro-F1 averages labels with positive reference support (64 test codes, support recomputed per bootstrap draw); all-label macro-F1 averages 71 with zero for undefined per-label F1. Thresholded CNN predictions use ≥0.40. For F tables the stored contrast is right minus left. 1F also supplies report-facing arm A minus arm B comparisons. |
| C1 | Complete triples contain original, targeted edit and irrelevant-lead control. Direction requires the signed (edited − original) prediction change to match the reference sign. Magnitude error compares the absolute sizes; absolute delta error also penalizes a sign reversal. Stable control means absolute change ≤20 ms PR or ≤0.05 mV ST. Joint success requires all three answers within tolerance, correct direction, and a stable control. Binary failures remain in the denominator; optional continuous changes require defined components. The group analysis resamples triplets; the sensitivity analysis resamples patients. Never pool ms and mV for a magnitude estimate. For zero successes, `numerical_results.csv` includes a separate exact one-sided patient-any-success upper bound. |
| X1 | LUDB uses independent annotations on the project renderer. Exclude two unparseable first-wave references and one specified-beat reference. Crops exclude 266 unsupported measure_steps rows. Native vs 2× compares 357 matched questions across the same signal target, with both image dimensions doubled. Use dimensionless box IoU or timing error in ms, with record clustering. Native crop vs full page uses only the exact intersection with locked full pages. F/final_freeze/reports/crops task summaries use patient clustering; W paired-resolution contrasts use record clustering. |
| H4 | Eight physical variants exclude digital and digital_green_grid. The ten-variant analysis includes them. Each clean question is paired once per retained variant. The four-task macro equally weights count exact, rate utility, interval tolerance accuracy, and amplitude tolerance accuracy. Comparison can be analyzed separately. Invalid answers fail utility. MAE_valid uses each arm/view’s defined responses; MAE_common_valid uses complete rows across arms and both views. Utility gain = tuned − baseline; MAE improvement = baseline error − tuned error. Retention = real gain / clean gain. Single-arm gains.csv suppresses ratios whose clean-gain lower CI is nonpositive. The direct contrast compares grounding and perception retention relative to pretrained. Its CI uses the paired draws. The bootstrap uses synchronized weights across 108 patients; n_patients in each task counts contributors. |
| R1 | Corrected independent 1G full ten-variant analysis. Record-clustered primary intervals use underlying records; patient sensitivity is explicitly labeled. The five-task composite includes comparison, and four-task quantitative utility omits comparison. The difference in degradation is (grounding degraded − clean) − (perception degraded − clean). Repeated clean references are paired with their own underlying degraded items. |
