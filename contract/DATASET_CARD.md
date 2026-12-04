# Dataset card: frozen pools

The frozen train, val, and test pools, and the four test sets. Every file follows `contract/SPEC.md` (contract version 2) and passes the validator with the split manifest. The training arms are composed from these pools at a fixed budget. The pools are not the arms. Read "Composing arms from the frozen pools" in the SPEC before you compose one.

| | |
|-|-|
| Contract version | 2 |
| Built | 2026-11-28 to 2026-11-29, on CPU (8 ECG-Image-Kit workers) |
| Generator | branch `data-prep/changes-2-14`. Rendered at `66c5a5f` plus `pipeline/pools.py`. Samples were finalized by the commit that adds this card (see "Changes after rendering") |
| Seed | 0 (`python -m pipeline.pools build --seed 0`) |
| Render time | 18.05 h in all: train 3.78 h clean and 9.87 h distorted; val 0.67 h and 1.52 h; test 0.66 h and 1.55 h |
| Gemini spend | $34.93 in all: $32.15 for the pools and $2.78 in change 9. The cap was $75 |
| Validator | 0 issues on every file below, with `--manifest data/manifests/split_manifest.csv` |
| Patient leakage | 0 patients in more than one split, across every pool file |

## Get the data

The generated pools and test sets are not distributed with this repository. Rebuild them from the public source datasets with the commands under "Rebuild" below; the hashes in this card show whether a rebuild matches the files used in the experiments.

A build produces two folders:

- `pools_shards/`: 79 tar archives, one per shard of 400 records, about 25 GB. They hold the images and each shard's `samples.jsonl`.
- `pools/`: the merged `.jsonl` files, `stats.json`, and `test_sets.tar` (the four test sets with their images).

Unpack them into one folder. The image paths in the `.jsonl` files then resolve:

```sh
mkdir -p pools
cp -r <build>/pools/* pools/
for f in <build>/pools_shards/*.tar; do tar -xf "$f" -C pools; done
tar -xf pools/test_sets.tar -C pools
python -m pipeline.validate pools/val/perception.jsonl
```

Unpack the images to a local disk rather than a network or synced drive; reading 100,000 images over a network is slow.

Check the hashes below before you report a score, so every result comes from the same files.

## Pools

Image paths in a pool file are relative to its split folder, for example `clean/shard_000/images/ptbxl_00001__s1.png`.

| File | Samples | Images | sha256 |
|-|-|-|-|
| `train/perception.jsonl` | 543,550 | 24,368 | `adfe68b3c8641240c3c52e043bd050ad9b91ad65fa694122ea92d72988242e00` |
| `train/diagnosis.jsonl` | 24,368 | 24,368 | `049bf40d3e1313553bebe8d5375174017daf3d6916df8a383dc90722ec4166d6` |
| `train/gemini.jsonl` | 38,989 | 13,792 | `e9f3480b98ba246ea91e3ec905591728247ea732034e4d6e5940f95cefc2790e` |
| `val/perception.jsonl` | 70,982 | 3,183 | `decc3495b43d0dc06eef6326838d8a247e1e8dff8c996d5acbde5d09a996ccff` |
| `val/diagnosis.jsonl` | 3,183 | 3,183 | `c47c0d99201744dd87be4bdf0fec4f68426e9d117baf22e8dcc8a590f5cf7e8b` |
| `val/gemini.jsonl` | 3,898 | 1,513 | `c3150905d791c7889bc4758af9f10e86d7ce80578e0b995866ca7613bf9a5f10` |
| `test/perception.jsonl` | 71,356 | 3,198 | `252fa2153ec34b50c08133a6c9f687c7b744ae0c7005a0af34b24122b32563c9` |
| `test/diagnosis.jsonl` | 3,198 | 3,198 | `8b2f27b76239cc45632c4c8908a2388b2718b30a1b810d914efc2c89fb95c271` |

- **Records.** Each split renders every PTB-XL record that it holds and that has agreed labels: 16,368 train, 2,183 val, and 2,198 test. Train leaves out excluded records (see Exclusions). Val and test keep them, because exclusion only protects training from benchmark overlap.
- **Renders.** Every record has one clean render (PNG). A random subset also has one distorted render (JPEG at quality 90, sample IDs with `_d`): 8,000 train, 1,000 val, and 1,000 test records. Diagnosis has one sample per render.
- **Perception and diagnosis.** `perception.jsonl` holds every task except `diagnosis`. `diagnosis.jsonl` holds `diagnosis` only.
- **Gemini.** `gemini.jsonl` holds Gemini variants of 20,000 train and 2,000 val samples, drawn at random from both pools with seed 0. Every sample got a rephrased question (`wording: gemini_rephrase`, sample ID ending `__gr`). The ones whose reasoning passed the numeric filter also got a sample with `reasoning` (ID ending `__rs`): 18,989 of 20,000 train and 1,898 of 2,000 val (94.9%). Every rephrasing passed. A variant is a new sample, so it carries no `group`.

Samples per task:

| Task | train | val | test |
|-|-|-|-|
| layout | 48,736 | 6,366 | 6,396 |
| count | 23,290 | 3,085 | 3,071 |
| rate | 24,126 | 3,159 | 3,174 |
| interval | 113,817 | 14,826 | 14,929 |
| amplitude | 73,092 | 9,545 | 9,590 |
| comparison | 91,175 | 11,869 | 11,976 |
| point_fiducial | 48,722 | 6,366 | 6,396 |
| box_wave | 48,241 | 6,307 | 6,328 |
| localize_box | 23,692 | 3,102 | 3,114 |
| measure_steps | 48,659 | 6,357 | 6,382 |
| diagnosis | 24,368 | 3,183 | 3,198 |

### Comparison answers

The pools keep each comparison question at its natural rate, so "no" is the common answer for most measures:

| Template | train yes | train no | yes share (train, val, test) |
|-|-|-|-|
| `comparison_pr_v1` | 11,379 | 8,717 | 57%, 56%, 55% |
| `comparison_qtc_v1` | 4,127 | 18,550 | 18%, 17%, 18% |
| `comparison_qrs_v1` | 2,326 | 21,749 | 10%, 9%, 9% |
| `comparison_st_v1` | 690 | 23,637 | 3%, 4%, 3% |

Balancing these rates does not make the task a test of image reading. See Known issues.

## Test sets

Every test-set sample has `split: test`. Image paths are relative to the set's folder in `test_sets/`.

| Set | Samples | Images | sha256 of `samples.jsonl` | What it tests |
|-|-|-|-|-|
| `ludb` | 1,985 | 199 | `ab0e27c522ef8fdc9b7c60c55f7cd0266840e04c0e29e9ecbfc90c89cf9701b2` | Pointing and boxes against cardiologist annotations (LUDB, 199 records): 796 point, 794 box, 395 localize |
| `counterfactual` | 339 | 339 | `b1905c6f177dc8ec7c01dcbdd3fa4ba666fc461a88fda4ebe40909c3f51cb3a7` | 113 groups (24 PR, 89 ST). Each has an original, an edit to one lead, and a control edit to another lead. 100% of changed pixels are inside the edited lead for all 226 pairs |
| `real` | 14,700 | 1,100 | `09324ee2d6966dff1df9ac21846c2dcd59174a482b181d7a9731ad46f062deeb` | ECG-Image-Database scans and photos of 110 test-fold records, 10 degradations of 1,470 samples each. `pairs.csv` pairs each sample with its clean synthetic twin in `test/perception.jsonl` or `test/diagnosis.jsonl` (all 14,700 present) |
| `crops` | 980 | 978 | `26520a4c773fa1699a27ffb5717349daf1186178b14ab590af95b35eef197ace` | Per-lead crops of test pages with shifted targets: 490 at native size (`variant:crop`) and 490 doubled (`variant:crop_x2`) |

None of the 110 real-image records is in the training pool.

## Labels and exclusions

- **Agreed labels.** Measurement answers use only values on which PTB-XL+'s 12SL and ECGDeli agree within ±20 ms or ±0.05 mV. Share of values kept, over all records (`data/labels/retention.csv` has the share per superclass): RR 99.0%, QRS 98.7%, P amplitude 97.9%, R amplitude 97.3%, T amplitude 97.2%, S amplitude 97.0%, QT 93.6%, QTc 92.9%, ST 87.4%, PR 82.4%.
- **Exclusions.** 3,277 PTB-XL records are excluded from training because they or their patient appear in ECGBench or in the ECG-Image-Database (`data/manifests/split_manifest.csv`, column `exclusion_reason`). By split: train 1,050, val 112, test 2,115. Test has the most because ECGBench uses most of fold 10.

## Changes after rendering

The images were rendered once. Three fixes found during the checks changed only samples, not images:

- **Targets off the page.** 15 rendered samples had a point or box below the bottom edge of the page. These were records with very deep waves (−2.4 to −6.8 mV) in the bottom row. `merge` drops them, and the generator now skips such targets.
- **Beat numbering on LUDB.** LUDB counted a beat when its QRS was inside the panel. It now uses the PTB-XL rule from the SPEC: every labelled wave of the beat must be inside the panel. The LUDB set was rebuilt.
- **Gemini groups.** Gemini variants of consistency-pair samples kept their group, which left groups with one member. Variants now carry no group.

## Known issues

These were found on 2026-11-30 and 2026-12-01, after the pools were frozen and the first models were trained. The files are unchanged, so results stay comparable.

### Beat numbers can differ from a count of visible beats

Beats are numbered among complete beats (see `beat` in the SPEC). A beat whose P or T wave is cut off at the edge of a panel is skipped, even when its whole QRS is visible. A reader who counts QRS complexes from the left then gets a different number.

| Data | Short panels with a visible whole QRS before the labelled beat 1 |
|-|-|
| PTB-XL, 204 test-fold records | 393 of 2,414 (16.3%) |
| LUDB, annotated panels | 172 of 1,185 (14.5%) |

This affects `point_fiducial`, `box_wave`, `localize_box`, `measure_steps` and the consistency pairs. For `localize_box` ("Where is the first QRS complex") the label can be wrong outright. Report spatial scores with and without the affected samples. Training kept this numbering, so a trained model can learn the rule and an untrained model cannot.

[`beat_numbering.csv`](beat_numbering.csv) marks every point and box question in the frozen 180 and 900 cohorts, LUDB and crops. `cohort` and `sample_id` identify a question. `status` is:

- `agree`: the labelled beat or wave is the same one a reader counts.
- `differ`: an earlier whole visible QRS (or, for `localize_box`, an earlier whole wave of that kind) gives a different answer.
- `ambiguous`: it depends on whether a reader counts a beat or wave that is partly cut off.
- `unresolved`: the target could not be matched to a labelled beat within 6 ms. Leave it out.

| Cohort | agree | ambiguous | differ | unresolved |
|-|-|-|-|-|
| `test_900` (300 spatial questions) | 227 | 26 | 36 | 11 |
| `val_180` (60) | 47 | 5 | 7 | 1 |
| `ludb` (1,985) | 1,537 | 250 | 198 | 0 |
| `crops` (714) | 550 | 50 | 84 | 30 |

Score on `agree`, and report the full set beside it. The statuses come from the PTB-XL+ fiducials and the LUDB annotations, so a beat that neither source lists is not seen.

### Boxes that collapse when rounded

16 box answers have zero width or height after rounding to the 0 to 1000 grid (12 in train perception, 1 in val, 3 in LUDB). The validator does not check this. A scorer that rejects such boxes leaves them out.

LUDB first numbered beats by whole visible QRS complexes. It was changed to the PTB-XL rule on 2026-11-29, which made this issue worse for LUDB. The current LUDB overlays have not been reviewed by a person.

### `comparison` and `layout` can be answered without the image

`comparison` asks about the cutoff nearest to the true value, so the cutoff predicts the answer: "PR at least 120 ms" is "yes" 96% of the time, and "PR at least 200 ms" is "no" 82% of the time. `layout` has 13 different questions, and each always has the same answer, because every page uses the same layout.

### Image-free baselines

A model that reads the image has to beat these. They answer from the question text alone, with the most common answer or the median in 20,000 train samples, and are scored on 2,000 val samples. Diagnosis always answers "NORM, SR" on all 2,198 test-fold records.

| Task | Image-free score |
|-|-|
| `box_wave` | mean IoU 0.049 (n = 195) |
| `localize_box` | mean IoU 0.041 (n = 84) |
| `point_fiducial` | mean timing error 434 ms, median 344 ms (n = 153) |
| `interval` | 50.5% within 20 ms (n = 406) |
| `amplitude` | 37.5% within 0.05 mV (n = 291) |
| `rate` | mean absolute error 11.5 bpm (n = 91) |
| `count` | 15.9% exact (n = 82) |
| `comparison` | 93.2% accuracy, 82.8% balanced accuracy (n = 264) |
| `layout` | always the same answer per question in train |
| `diagnosis` | micro-F1 0.503 |

## Rebuild

```sh
python -m pipeline.pools build --dest <archive folder>   # renders the 79 shards, resumable
python -m pipeline.pools merge
python -m pipeline.pools gemini-input --gemini train 20000 --gemini val 2000
python -m pipeline.gemini --samples data/pools/train/gemini_input.jsonl --n 20000   # likewise val with --n 2000
mv data/pools/train/gemini_samples.jsonl data/pools/train/gemini.jsonl              # likewise val
python -m pipeline.pools check
python -m pipeline.pools stats
```

Gemini responses are cached by prompt in `data/gemini_cache/`, so a rerun with the cache costs nothing. Without the cache, the reruns produce different wording.
