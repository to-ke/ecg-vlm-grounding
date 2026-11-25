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
