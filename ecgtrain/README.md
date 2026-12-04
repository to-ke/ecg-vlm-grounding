# WaveGround: model training and evaluation

Training and evaluation code for the ECG visual-grounding project. This package is part of the shared ECG research repository. Dataset construction and the sample contract are maintained in [`ecgdata/`](../ecgdata/) and [`contract/`](../contract/).

## Code map

| File | Purpose |
| --- | --- |
| `ecgtrain/train_fastpatch.py` | Qwen3.5-4B LoRA training for the three perception arms |
| `ecgtrain/train_diagnosis.py` | Diagnosis-only training and diagnosis transfer from an existing adapter |
| `ecgtrain/train_cnn.py` | Image-only ResNet-50 multilabel diagnosis baseline |
| `ecgtrain/eval_checkpoint.py` | Full validation, checkpoint selection and held-out perception evaluation |
| `ecgtrain/eval_diagnosis.py` | Strict SCP-code diagnosis scoring and evaluation |
| `ecgtrain/eval_external.py` | Counterfactual, LUDB, crop and real-image evaluation |
| `ecgtrain/eval_image_control.py` | Original pretrained image-shuffle control |
| `ecgtrain/eval_shuffle.py` | Fine-tuned models on the same saved donor pairs |
| `ecgtrain/eval_baselines.py` | Original question-only statistical prior and Gemini Flash baseline |
| `ecgtrain/prepare_perception_arm.py` | Reconstruct each control from the frozen mixed-task training cohort |
| `ecgtrain/mvp.py`, `inference.py` | Shared prompts, parsing, scoring and generation |
| `ecgtrain/prepare_cohorts.py` | Initial cohort construction and audit |
| `ecgtrain/analysis/` | CPU statistical replay and paired uncertainty estimates |
| `ecgtrain/tests/` | Training, evaluation and statistical regression tests |

## Setup

Use Python 3.12 for the shared environment. Training and model inference require Linux and a BF16-capable CUDA GPU; statistical replay of saved predictions runs on CPU. Production used A100 40 GB, PyTorch 2.9.1+cu129, Transformers 5.24.1 and PEFT 0.22.0. Install the appropriate CUDA PyTorch wheel and matching torchvision first; then install the dependencies in `ecgtrain/requirements.txt`. The original fast-kernel environment is not included. Performance without those optional kernels may differ.

Install the shared data dependencies and training requirements from the repository root:

```bash
python -m pip install -r ecgdata/requirements.txt -r ecgtrain/requirements.txt
```

For live Gemini baseline evaluation only, install the lightweight dependencies instead (no PyTorch training stack required):

```bash
python -m pip install -r ecgdata/requirements.txt -r ecgtrain/requirements-gemini.txt
```

The regression suite passed against the supplied shared data contract on CPU (58 tests, including the archived counterfactual check when `WAVEGROUND_REPLAY` points to replay outputs). Some model-wiring tests use mocks; the suite does not verify a full GPU installation or combined clean-environment dependency resolution. For exact historical inference, use the recorded production versions and compatible CUDA wheels; other PyTorch/torchvision versions have not been verified.

Run commands from the repository root. Cache the pinned Qwen model and processor before offline evaluation, and keep full image resolution (`WG_HALF_RES=0`). Do not run Python with `-O` or set `PYTHONOPTIMIZE` to a nonzero value, since evaluation relies on assertions.

```bash
export HF_HUB_OFFLINE=1
export WG_HALF_RES=0
python -m unittest discover -s ecgtrain/tests -q
```

Use the existing frozen data and audits from the project. Each cohort directory must contain `train.jsonl`, `val.jsonl`, `test.jsonl`, and `audit.json`, with valid relative image paths. Diagnosis also requires the frozen 71-code vocabulary in its audit. The production evaluator checks exact manifest hashes: regenerating a different dataset will not pass. The frozen datasets, arm-specific training manifests, saved adapters and original shuffled-image donor reference are retained separately. External access and redistribution terms are not yet finalized.

## Experiments

| Arm | Training examples | Validation-selected checkpoint |
| --- | ---: | ---: |
| Grounding | 32,832 | 4100 |
| PO-B (equal budget) | 32,832 | 3900 |
| PO-E (equal nonspatial exposure) | 21,888 | 2736 |
| Diagnosis only | 16,000 | 2000 |
| Grounding → diagnosis | 16,000 additional | 2000 |
| PO-B → diagnosis | 16,000 additional | 2000 |
| ResNet-50 | 16,000 per epoch, 12 epochs | Epoch 6 |

The perception trainer takes the first N rows of the supplied arm-specific frozen training manifest, then shuffles those rows with seed 42. The three arms need their respective prepared training manifests; changing only `--n` does not create the ablation. Validation/test manifests are shared. Both diagnosis-transfer arms start from the **final** step-4104 parent adapter and use a fresh optimizer.

### Reproduce the two perception controls

Place the output cohort directories beside the frozen mixed-task cohort so relative image paths resolve to the original shards. The equal-budget arm takes the first 32,832 nonspatial rows. The exposure-matched arm takes all 21,888 nonspatial rows among the first 32,832 mixed-task training examples.

```bash
python -m ecgtrain.prepare_perception_arm --source data/locked_v1 --arm equal-budget --out data/perception_only
python -m ecgtrain.prepare_perception_arm --source data/locked_v1 --arm exposure-matched --out data/exposure_matched
```

### Train a perception arm

```bash
python -m ecgtrain.train_fastpatch \
  --cohorts data/locked_v1 --out data/runs/grounding \
  --mode train --n 32832 --accum 8 --preset qv16 \
  --lr 0.0001 --seed 42 --val-n 36 --save-every 50 --val-every 100
```

Use the corresponding frozen training manifest and example count for each control. Training writes immutable step directories and JSONL loss logs.

### Train diagnosis and evaluate

```bash
python -m ecgtrain.train_diagnosis \
  --cohorts data/diagnosis --out data/runs/diagnosis_only \
  --mode train --n 16000 --accum 8 --preset qv16 \
  --lr 0.0001 --seed 42 --val-n 36 --save-every 50 --val-every 100
```

For diagnosis transfer, append `--init-adapter data/runs/grounding/step_004104` for Grounding → diagnosis, or `--init-adapter data/runs/perception_only/step_004104` for PO-B → diagnosis (assuming the PO-B run was saved there). Use a fresh output directory. The optimizer is restarted, not resumed.

```bash
python -m ecgtrain.eval_diagnosis --cohorts data/diagnosis \
  --out data/results/diagnosis_only --split val --run data/runs/diagnosis_only
python -m ecgtrain.eval_diagnosis --cohorts data/diagnosis \
  --out data/results/diagnosis_only --split test \
  --selected data/results/diagnosis_only/diagnosis/val/selection.json
```

Use `--pretrained` for zero-shot Qwen or `--prior modal-set` / `--prior marginal-top-k` for the train-only diagnosis priors, in place of `--selected` on `--split test`. The prior evaluations do not require model inference or ECG images.

### Evaluate perception

```bash
python -m ecgtrain.eval_checkpoint --cohorts data/locked_v1 \
  --out data/results/grounding --split val --run data/runs/grounding
python -m ecgtrain.eval_checkpoint --cohorts data/locked_v1 \
  --out data/results/grounding --split test \
  --selected data/results/grounding/perception/val/selection.json
```

Use `--pretrained` instead of `--run`/`--selected` for the fixed base model. For a fixed final-budget sensitivity evaluation, use `--adapter data/runs/grounding/step_004104` during validation with a separate output root, then evaluate that receipt. Do not pick checkpoints using test metrics.

### CNN baseline

```bash
python -m ecgtrain.train_cnn --cohorts data/diagnosis \
  --out data/runs/cnn --epochs 12 --batch 16 --workers 6
```

### External and shuffled-image evaluation

```bash
python -m ecgtrain.eval_external --root data/extended_staging/test_sets \
  --sets counterfactual ludb crops --adapter data/runs/grounding/step_004100 \
  --out data/results/external_grounding
python -m ecgtrain.eval_external --root data/extended_staging/test_sets \
  --sets real --paired-clean --work . \
  --adapter data/runs/grounding/step_004100 --out data/results/real_grounding
```

The paired-clean evaluation expects `data/pools` and `data/extracted` under `--work`. For pretrained external evaluation omit `--adapter`.

```bash
python -m ecgtrain.eval_image_control --cohorts data/locked_v1 \
  --out data/results/pretrained_shuffle
python -m ecgtrain.eval_shuffle --arm grounding --cohorts data/locked_v1 \
  --reference data/results/pretrained_shuffle/qwen_shuffled_test_v1.jsonl \
  --adapter data/runs/grounding/step_004100 --out data/results/grounding_shuffle
```

For exact adapted shuffle reproduction, use the original saved donor reference (`qwen_shuffled_test_v1.jsonl`). Its SHA-256 digest is pinned in the analysis protocol; verify it against the digest in [training configurations](docs/training_configs.md). `eval_shuffle.py` checks the frozen test cohort, all 600 patient- and image-disjoint donor pairs, prompts, and the pinned adapter weight hash. Use `--arm grounding` for Grounding (step 4100), `--arm perception` for PO-B (step 3900), or `--arm exposure` for PO-E (step 2736). Newly trained adapters will not necessarily match the historical hash pins; evaluate them separately rather than replacing the historical identities.

### Statistical and Gemini baselines

The production statistical prior groups the full 543,550-row training pool by task and normalized question. Gemini 3.8 Flash (`gemini-3.8-flash`) used Low thinking, a 2,048-token output limit and provider-default temperature. The test command below evaluates all 900 questions and makes live API calls; use `--split val` for the nine-question pilot (one example per task). Use environment-based provider credentials for live Gemini evaluation. Archived predictions are the reference for exact numerical reproduction. The primary fitted prior is preserved in [`ecgtrain/evidence/statistical_priors.json`](evidence/statistical_priors.json); its original final fitting driver was not recovered. The prior command below refits the lookup from the full training pool; it is not guaranteed to reproduce the archived prior exactly. For exact replay, use the archived object and the procedure in [prior provenance](docs/statistical_prior.md).

```bash
python -m ecgtrain.eval_baselines --baseline prior --cohorts data/locked_v1 --train-pool data/pools/train/perception.jsonl --split test --out data/results/baselines
python -m ecgtrain.eval_baselines --baseline flash --cohorts data/locked_v1 --split test --out data/results/baselines
```

See [training configurations](docs/training_configs.md), [evaluation policy](docs/evaluation.md) and [numerical evidence](evidence/README.md). Model weights, individual predictions and ECGs are retained separately from source code. External artifact access is not yet finalized.

## Statistical reproduction (CPU)

The consolidated analysis package reproduces the reported statistics from saved predictions, probability arrays, frozen manifests and the archived fitted prior. No GPU, ECG image files, model weights or live API calls are needed for the paper-facing statistical workflows. Use the recovered private artifact directory, not a regenerated test set.

```bash
python -m ecgtrain.analysis --help
export INPUTS="/path/to/recovered-artifacts"
export RESULTS="/path/to/new-paper-replay"
python -m ecgtrain.analysis primary --config "$INPUTS/capture/final_freeze/configs/primary.json" --out "$RESULTS/primary"
```

Adjust the paths for your environment and choose a new output directory for each run. See [analysis usage](analysis/USAGE.md) for the complete eleven-workflow replay recipe, input requirements, numerical checks and statistical regression tests. Outputs are CSV tables and JSON provenance receipts; keep generated outputs outside Git. The separate `real` workflow is a historical sensitivity, not the primary eight-physical-variant result.

Four selected/fixed-budget perception adapters have been recovered locally; the PO-E adapter, three diagnosis adapters and CNN weights have not been located in the inspected archives. This limits inference replay but does not block statistical replay.

## Research use

WaveGround is an academic research implementation, not validated for clinical diagnosis, triage or medical decision-making. Signal-derived references and algorithmic agreement are not clinician-adjudicated ground truth; localization improvements do not establish clinical reliability. See the shared dataset documentation for upstream dataset attribution and access requirements.
