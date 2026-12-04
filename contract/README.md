# contract/

The sample format and dataset documentation. The data pipeline (`pipeline/`) writes samples in this format, and the training and evaluation code (`train/`) reads them.

- `SPEC.md`: the on-disk format of one sample, with `contract_version`. Start here.
- `schema.json`: the machine-readable form of the spec.
- `DATASET_CARD.md`: the train, validation and test pools and the four test sets: how they were built, counts, hashes and known issues.
- `beat_numbering.csv`: which point and box test questions are safe to score, given the beat numbering issue in the dataset card.
- `PILOT.md` and `pilot/`: a frozen 175-question pilot set for zero-shot runs, with its hashes.
- `examples/valid/` and `examples/broken/`: hand-written samples. Every valid example passes the validator, and every broken one fails it.

Check any sample file against the format with:

```sh
python -m pipeline.validate <path>
```

Changes to the format raise `contract_version` in `SPEC.md`.
