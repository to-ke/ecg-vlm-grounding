# contract/

The interface between data preparation and training/eval. Data prep owns this folder. Training/eval reads it.

It holds:

- `SPEC.md`: the on-disk format of one sample, with `contract_version`. Start here.
- `schema.json`: the machine-readable form of the spec.
- `PILOT.md` and `pilot/`: the frozen pilot question set for zero-shot runs, with its hashes.
- `DATASET_CARD.md`: the frozen train, val, and test pools and the four test sets: where to get them, counts, hashes, and how they were built, and their known issues.
- `beat_numbering.csv`: which frozen point and box questions are safe to score, given the beat numbering issue in the card.
- `examples/valid/` and `examples/broken/`: hand-written samples. Every valid example passes the validator, and every broken one fails it.

The validator lives in `ecgdata/validate.py`. Run it with:

```sh
python -m ecgdata.validate <path>
```

Any change to the format bumps `contract_version`, and its commit message starts with `contract:`.

See change 1 (`ecg-data-contract`) in `plans/data-prep-plan.md`.
