# WaveGround: teaching a vision-language model to find waves on ECG images

Vision-language models (VLMs) can name a diagnosis from an ECG image without showing that they read the waveform. WaveGround renders PTB-XL recordings as paper ECG pages whose wave boundaries are known to the pixel, turns each page into questions with checkable answers, and fine-tunes Qwen3.5-4B with and without spatial supervision under controlled training budgets.

Main findings:

- Grounding training improved wave localization far beyond perception-only training (mean box IoU 0.354 and 0.371 vs 0.017 and 0.009), including on cardiologist-annotated LUDB recordings.
- All fine-tuned models measured intervals and amplitudes better than pretrained Qwen, but grounding gave no consistent numerical advantage, and predictions barely tracked single-wave edits.
- Perception training improved supported-label macro-F1 for diagnosis but not micro-F1, with no clear additional benefit from grounding.
- On physical scans and photos, models kept 82-85% of their non-spatial gains.

## Repository layout

| Path | Contents |
|-|-|
| [`ecgdata/`](ecgdata/) | Data pipeline: agreed measurement labels, patient-level splits, rendering with ECG-Image-Kit, pixel-exact targets, question generation, test sets and the validator |
| [`ecgtrain/`](ecgtrain/) | LoRA training, evaluation, baselines and statistical analysis |
| [`contract/`](contract/) | The sample format (`SPEC.md`, `schema.json`), example samples, the dataset card, and a frozen pilot set |

## Setup

Python 3.12. Install the data and training dependencies from the repository root:

```bash
python -m pip install -r ecgdata/requirements.txt -r ecgtrain/requirements.txt
```

Training and model inference need Linux and a BF16-capable CUDA GPU; see [`ecgtrain/README.md`](ecgtrain/README.md) for versions. Rendering calls ECG-Image-Kit in its own Python 3.10 environment; see [`ecgdata/README.md`](ecgdata/README.md).

Run the tests:

```bash
python -m pytest ecgdata/tests
python -m unittest discover -s ecgtrain/tests -q
```

## Data

The source datasets are public on PhysioNet. Download them into `data/raw/` (or set `ECG_DATA` to another folder):

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/)
- [LUDB 1.0.1](https://physionet.org/content/ludb/1.0.1/)

The pipeline then builds the split manifest, agreed labels, rendered pages and question pools. [`contract/DATASET_CARD.md`](contract/DATASET_CARD.md) lists the build commands, counts, file hashes and known issues of the frozen dataset used in the experiments. Generated data is git-ignored.

Every generated file can be checked against the format:

```bash
python -m ecgdata.validate <path> --manifest data/manifests/split_manifest.csv
```

## Experiments

[`ecgtrain/README.md`](ecgtrain/README.md) gives the commands for each training arm (grounding, equal-budget and equal-exposure perception controls, diagnosis transfer), the baselines (pretrained Qwen, Gemini, question-only prior, ResNet-50) and the evaluations (held-out PTB-XL, waveform edits, LUDB, crops, real scans and photos).

## Authors

Brian Chiu and Kevin Truong, College of Computing, Data Science, and Society.

## License

Code is released under the [MIT License](LICENSE). The source datasets keep their own PhysioNet licences.
