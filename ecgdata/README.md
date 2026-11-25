# ecgdata/

Data preparation package. Owner: data prep.

- One module per plan change, such as `validate.py`, `splits.py`, `labels.py`, and `render.py`.
- Tests go in `ecgdata/tests/`, notebooks in `ecgdata/notebooks/`, and dependencies in `ecgdata/requirements.txt`.
- Generated output goes to `data/`, which is git-ignored.

The plan is in `plans/data-prep-plan.md`.

## Coordinate probe

`probe_qwen_coords.py` checks which coordinate format a Qwen checkpoint answers in. It needs a GPU, so run it on Colab only, never locally. The 9B model in bf16 needs about 18 GB of GPU memory, so use an L4 or larger.

It needs `torch`, `transformers`, and `pillow`. Colab has all three. The recorded run used torch 2.14.1 and transformers 5.24.1.

On the Colab runtime, from the folder that holds the script:

```sh
python probe_qwen_coords.py --model Qwen/Qwen3.5-4B --model Qwen/Qwen3.5-9B
```

It writes `probe_qwen_coords_result.json` to the current folder. The recorded result is `ecgdata/probe_qwen_coords_result.json`, and `contract/SPEC.md` gives the verdict.

## Rendering with ECG-Image-Kit

`render.py` calls ECG-Image-Kit as a separate program, because the kit needs Python 3.10 and pins packages (spacy 3.2.6, pydantic 1) that conflict with this package. Set it up once on Linux or WSL:

```sh
git clone https://github.com/alphanumericslab/ecg-image-kit.git data/vendor/ecg-image-kit
git -C data/vendor/ecg-image-kit checkout 27b90f5
uv venv -p 3.10 ~/.venvs/ecgkit
VIRTUAL_ENV=~/.venvs/ecgkit uv pip install -r data/vendor/ecg-image-kit/codes/ecg-image-generator/requirements.txt
```

Distorted renders (`--distort`) also use the kit's handwriting effect, which needs a scispacy model in the kit environment:

```sh
VIRTUAL_ENV=~/.venvs/ecgkit uv pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.0/en_core_sci_sm-0.5.0.tar.gz
```

`ECG_IMAGE_KIT_PYTHON` and `ECG_IMAGE_KIT_DIR` override the default paths `~/.venvs/ecgkit/bin/python` and `data/vendor/ecg-image-kit/codes/ecg-image-generator`. Run `ecgdata` itself from a separate environment with `ecgdata/requirements.txt` installed. The kit test in `tests/test_render.py` runs only where the kit is installed.

To render 50 records and check the mapping: `python -m ecgdata.render --records 50 --overlays 5`.
