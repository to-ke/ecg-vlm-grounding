# WaveGround paper analysis

Run from the shared repository root with its accepted `ecgtrain` evaluation modules, `ecgdata.contract`, and installed statistical dependencies (Python 3.11+, NumPy, pandas, Pydantic 2 and Pillow; scikit-learn for the statistical regression tests). All paper commands read saved predictions or probabilities and run on CPU. Python assertions protect input alignment. Use a standard interpreter with assertions enabled.

## Reproduce the paper

Set `INPUTS` to the destination created by the private recovery tool. Its immediate children include `capture/` and `WaveGround_Analysis/`. Set `RESULTS` to a new private output location. Each analysis writes CSV tables and a JSON receipt with input SHA-256 hashes, settings and software versions. The CLI rejects an existing suite output directory.

```bash
export INPUTS="/path/to/recovered-artifacts"
export RESULTS="/path/to/new-paper-replay"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cfg="$INPUTS/capture/final_freeze/configs"
spec=ecgtrain/analysis/configs
prior="$INPUTS/capture/final_freeze/gpu2/results/phase4/statistical_prior_test.jsonl"

(
set -e
for suite in primary fixed diagnosis counterfactual ludb crops; do
    kind="$suite"
    if [ "$suite" = fixed ]; then kind=primary; fi
    python -m ecgtrain.analysis "$kind" --config "$cfg/$suite.json" --out "$RESULTS/$suite"
done
for suite in shuffle pretrained_shuffle; do
    python -m ecgtrain.analysis "$suite" --config "$cfg/$suite.json" --prior-predictions "$prior" --out "$RESULTS/$suite"
done
for suite in spatial prior robustness; do
    python -m ecgtrain.analysis "$suite" --config "$spec/$suite.json" --input-root "$INPUTS" --out "$RESULTS/$suite"
done
WAVEGROUND_REPLAY="$RESULTS" python -m unittest ecgtrain.tests.test_analysis ecgtrain.tests.test_shuffle
)
```

Paths inside a config resolve against its parent, or against `--input-root` when given. The three included configs bind the recovered files by name. They can point to a different layout without editing Python. The primary fitted object defaults to the accepted `ecgtrain/evidence/statistical_priors.json`; a `fit` field can point to the identical object elsewhere. The private recovery manifest gives archive members and fingerprints for the external inputs.

| Workflow | External input contract | Main CSV output |
| --- | --- | --- |
| Primary and fixed | `primary.json` and `fixed.json` name the locked 900-question manifest, prior/Gemini logs, and raw/scored logs for the selected or step-4,104 adapters. | `primary_comparison`, `paired_differences` |
| Spatial | `configs/spatial.json` names the primary and fixed logs, `beat_numbering.csv` and `panel_assignments.csv`. Panel membership is recomputed from the homography, panel geometry and predicted centers, then checked against the archived per-question flags. | `spatial_metrics`, `spatial_contrasts`, `checkpoint_composites`, `joint_panel_contrasts` |
| Shuffle | `shuffle.json` identifies donor assignments, selection receipts, correct-image configs and both prediction conditions. `pretrained_shuffle.json` identifies the original donor log and paired Qwen predictions. The optional prior path adds comparison with the saved question-only answers. | `primary_comparison`, `paired_differences`, `shuffle_prior_agreement` |
| Archived prior | Locked primary test manifest, fitted object and `statistical_prior_test.jsonl`. All 900 IDs must have an exact lookup hit and matching structured prediction. | `coverage` |
| Diagnosis | `diagnosis.json` identifies the locked 900 examples, strict generated predictions, saved diagnosis priors, CNN probability/truth/ID/label arrays, validation threshold and reference CNN metrics. | `diagnosis_comparison`, `paired_differences`, `diagnosis_per_label` |
| Waveform edits | `counterfactual.json` identifies the 339-role manifest and each model's raw/scored logs. Groups are joined by ID and role. | `counterfactual_summary`, `response_decomposition`, `target_control`, `specificity_contrasts` |
| LUDB and crops | The respective configs identify manifests, raw/scored logs and per-model exclusion files. The recovered exclusion records equal the original suite lists, including reason and task (3 LUDB, 266 crop exclusions). Native/crop IDs, scaling, image identity, targets and questions are checked. | `ludb_metrics`, `ludb_contrasts`, `crop_changes`, `crop_interactions` |
| Physical images | `configs/robustness.json` lists clean and real manifests, `real_membership.csv`, six scored logs, the 100,000-row locked training manifest and frozen files for the prior cross-check. | `metrics`, `gains`, `direct_contrasts`, `retention_denominators` |

Defaults are seed 42 and 5,000 percentile bootstrap draws. Internal and physical-image estimates cluster by patient. LUDB and crop estimates cluster by record. In tables with `left`/`right`, differences are right minus left. Tables with `minuend`/`subtrahend` use those explicit signs. Crop interactions compare each arm's 2× minus native change on common defined pairs. The separately retained `real` command supports the older record-based population and linkage sensitivity with `real.json`. Use `robustness` for the paper's physical-image result.

## Replay checks

The consolidated CLI was run on original per-example inputs. It matched the estimates and both CI bounds of **2,239 applicable rows** in the 2,882-row staged numerical ledger (absolute and relative tolerance 1e−9). That comparison excludes rows outside its mapped endpoints, including superseded triplet-cluster intervals and additional historical sensitivities. All 48 staged decomposition rows and all 24 target/control rows matched in every column. All 339 model–triplet rows also matched the archived row-level audit for identities, signed deltas, stability and joint success. The later standalone decomposition driver was unavailable. Its categories and target/control pairing were reconstructed from the frozen role predictions and documented rules.

| Recalculated paper endpoint | Estimate [95% CI] | Population |
| --- | --- | --- |
| Spatial utility, Grounding − PO-B, selected | +0.37889 [0.34250, 0.41577] | 227 questions, 207 contributing patients |
| Same contrast, step 4,104 | +0.37510 [0.33599, 0.41272] | Same 227 questions. Both checkpoint contrasts reuse synchronized draws from the agreement cohort's 660 patients. |
| Jointly correct-panel first-wave IoU, Grounding − prior | +0.28789 [0.22989, 0.35149] | 69 questions, 66 patients |
| Jointly correct-panel first-wave IoU, Grounding − PO-B | +0.34147 [0.27167, 0.41214] | 43 questions, 42 patients |
| Grounding ST target − unrelated-control increase | +21.35 pp [10.00, 32.58] | 33/89 target increases, 14/89 control increases, 87 patients. PR was 9/24 in both conditions. |
| Crop interaction, Grounding − PO-B | First-wave IoU +0.12649 [0.07521, 0.17850]; specified-beat IoU +0.11790 [0.08748, 0.14869]; fiducial timing −58.90 ms [−163.87, 46.54] | 59, 171 and 122 jointly scored pairs respectively. The timing cohort contains 127 pairs before joint validity filtering. |
| Eight physical variants, four-task gain retained over pretrained Qwen | Grounding 81.990% [76.666, 87.431]; PO-B 84.456% [80.561, 88.368]; paired gap −2.466 pp [−6.896, 2.064] | 7,576 observations, 947 clean questions, 108 patients. Ten-condition sensitivity includes two digital variants. |

- Selected grounding count accuracy fell from 81% to 8% with frozen shuffled donors. The primary full-pool question prior matched 900/900 predictions from 929 archived keys fitted on 494,879 retained questions. Its original final serialization driver and unseen-question behavior remain unverified. The separate physical-image prior uses 100,000 locked training rows and agreed with the primary prior on 370 of 500 cross-checked measurement questions.
- On 900 diagnosis questions from 775 patients, Grounding transfer, PO-B transfer, diagnosis-only and ResNet-50 had micro-F1 of 0.586, 0.587, 0.579 and 0.684. Supported-label macro-F1 was 0.134, 0.126, 0.109 and 0.280. Support was reevaluated per bootstrap draw (64 supported test labels). Grounding minus diagnosis-only was +0.006 [−0.008, 0.022] micro-F1 and +0.024 [0.014, 0.037] supported macro-F1. All 77 rows of the independent priority diagnosis contrasts matched.
- Grounding control drift was nonzero on 38/113 triplets (16 PR, 22 ST); 112/113 stayed within tolerance. All three models had zero joint successes. The all-locked specificity denominator retains invalid pairs as a separate response category. The jointly valid sensitivity excludes them. Signed magnitudes remain in ms for PR and mV for ST.
- All 2,448 rows of the original H4 metrics, gains and contrast reference tables matched. For the original expression `g1/g0-p1/p0`, zero or near-zero meant an absolute clean-gain denominator at most 1e−12. Neither arm had any such draw, or a nonfinite denominator, in any task or scope. The minimum absolute denominator across all scopes was 0.235112. For the primary physical four-task composite, minima were 0.383810 (Grounding) and 0.438878 (PO-B). The original ratio and percentile CIs were retained. A different population could still yield an undefined ratio.
- All 25 statistical and donor regression tests passed with the data-backed check enabled during consolidation. The initial full staged suite ran 58 tests: 54 passed and four evaluation-workflow tests could not run successfully because PyTorch was missing. A subsequent independent CPU replay completed all eleven paper-facing workflows and all 58 tests using the archived production data contract and an environment with PyTorch. Final integration against the supplied partner checkout passed all 58 tests, including the archived counterfactual table regression. Primary, fixed-budget, diagnosis and counterfactual replays also completed without integrity findings; the remaining workflows were not all rerun during integration. Missing adapter and CNN weights do not enter these replays. No model was loaded for statistical replay.

## Source replacement

This package replaces the top-level `waveground_analysis/` and the paper-facing calculations formerly split across `analysis/beat_agreement/code/`, `analysis/extension/code/`, `analysis/final/analyze.py` and `analysis/robustness/analyze.py`. The two statistical test modules now live under `ecgtrain/tests/`. Beat-agreement adjudications and checkpoint selections are frozen inputs. The optional older record-level real-image workflow was regression-tested with fixtures during this consolidation. Its historical full-data sensitivity tables were not replayed here. Keep original archives privately. Historical figure assembly, independent audit drivers, training-history reconciliation and unreported explorations are outside this replacement.

The accepted bootstrap, input reconciliation, perception, shuffle and diagnosis modules were moved with their statistical definitions intact. Spatial, crop and retention calculations use the original agreement, extension and H4 implementations. Counterfactual scoring retains the original three-role scorer and uses final patient-clustered inference. The generic record-level real-image sensitivity and the paper's patient-level physical gain retention have different populations and estimands.
