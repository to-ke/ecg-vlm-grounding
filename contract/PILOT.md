# Pilot question set

The pilot set is a frozen set of 175 perception questions for zero-shot runs. It is in `contract/pilot/`, so a clone has everything needed.

| | |
|-|-|
| Questions | 175, 25 per task: layout, count, rate, interval, amplitude, comparison, diagnosis |
| Records | 50 PTB-XL records from fold 10 (`split` is `test`), none excluded in the split manifest |
| Images | 50 clean renders, 2200×1700 px, no distortion (`render.homography` is the identity) |
| `samples.jsonl` sha256 | `9fa33c3bb51b159d2571475009874b1bf037fdea8a4ef7990a91aa984c1707ef` |
| Images sha256 | `5056165b288e900e3a11bae7c32b473248181d2f4f251e2ceefa94f2cc69ed2e` |
| Contract version | 2 |
| Built | 2026-11-25 |

The images hash is the sha256 of the sorted output of `sha256sum images/*.png`, run in `contract/pilot/`. Check both hashes before reporting a score, so every result comes from the same set:

```sh
cd contract/pilot
sha256sum samples.jsonl
sha256sum images/*.png | sort -k2 | sha256sum
```

Validate it like any dataset:

```sh
python -m pipeline.validate contract/pilot
```

The samples follow `contract/SPEC.md`. Score them as its Scoring section says. Because the set was frozen, a change to the generator does not change it. A new pilot set gets new hashes and a new date here.

## How it was built

`python -m pipeline.pilot` picks 50 records with a fixed seed from the non-excluded test records, renders them, generates the change 5 templates, and draws 25 questions per task with the same seed. The non-excluded test records are few, 83 of 2,198, because ECGBench uses most of fold 10.

Within the set, "yes" answers to comparison questions follow how often each finding occurs, so they are not balanced: 20 of the 25 are "no". Report comparison accuracy next to that 80% baseline.
