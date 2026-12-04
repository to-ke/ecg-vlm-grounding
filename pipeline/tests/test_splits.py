import json
from pathlib import Path

import pandas as pd

from pipeline.splits import build_manifest, exclusion_counts, leakage_problems, load_manifest
from pipeline.validate import main as validate_main
from pipeline.validate import validate_paths

VALID = Path(__file__).resolve().parents[2] / "contract" / "examples" / "valid"


def db(rows):
    return pd.DataFrame(rows, columns=["ecg_id", "patient_id", "strat_fold"]).set_index("ecg_id")


def test_split_follows_fold_and_exclusions_are_recorded():
    m = build_manifest(db([(1, 10.0, 3), (2, 11.0, 9), (3, 12.0, 10)]), {"ecgbench": {3}, "ecg_image_db": {1, 3}})
    assert m.to_dict("records") == [
        {"record_id": "00001", "patient_id": "10", "strat_fold": 3, "split": "train", "excluded": True,
         "exclusion_reason": "ecg_image_db"},
        {"record_id": "00002", "patient_id": "11", "strat_fold": 9, "split": "val", "excluded": False,
         "exclusion_reason": ""},
        {"record_id": "00003", "patient_id": "12", "strat_fold": 10, "split": "test", "excluded": True,
         "exclusion_reason": "ecg_image_db;ecgbench"},
    ]
    counts = exclusion_counts(m).set_index("reason")
    assert counts.loc["ecg_image_db", "records"] == 2
    assert counts.loc["any", "train"] == 1


def test_patient_across_two_train_folds_is_fine_but_across_splits_is_leakage():
    same_split = build_manifest(db([(1, 7.0, 2), (2, 7.0, 5)]), {})
    assert leakage_problems(same_split, expected_records=2) == []
    leaky = build_manifest(db([(1, 7.0, 8), (2, 7.0, 9)]), {})
    assert any("more than one split" in p for p in leakage_problems(leaky, expected_records=2))


def test_record_count_must_match_the_release():
    m = build_manifest(db([(1, 7.0, 2)]), {})
    assert any("release" in p for p in leakage_problems(m))


def _manifest_for_examples(tmp_path, exclude=()):
    rows = []
    for line in (VALID / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        s = json.loads(line)["source"]
        if s["dataset"] == "ptbxl":
            rows.append((int(s["record_id"]), float(s["patient_id"]), s["strat_fold"]))
    m = build_manifest(db(sorted(set(rows))), {"ecgbench": set(exclude)})
    path = tmp_path / "manifest.csv"
    m.to_csv(path, index=False)
    return path


def test_manifest_round_trips(tmp_path):
    loaded = load_manifest(_manifest_for_examples(tmp_path, exclude=[1]))
    assert loaded["00001"].excluded and loaded["00001"].exclusion_reason == "ecgbench"
    assert loaded["00001"].split.value == "train"


def test_validator_accepts_samples_that_match_the_manifest(tmp_path):
    path = _manifest_for_examples(tmp_path)
    assert validate_paths([VALID], load_manifest(path)) == []
    assert validate_main(["--manifest", str(path), str(VALID)]) == 0


def test_validator_rejects_an_excluded_record_in_train(tmp_path):
    issues = validate_paths([VALID], load_manifest(_manifest_for_examples(tmp_path, exclude=[1])))
    assert [(i.code.value, i.sample_id) for i in issues] == [("E07", "ptbxl_00001__r0__interval_pr")]


def test_validator_rejects_a_record_missing_from_the_manifest(tmp_path):
    manifest = load_manifest(_manifest_for_examples(tmp_path))
    del manifest["00001"]
    issues = validate_paths([VALID], manifest)
    assert {i.code.value for i in issues} == {"E07"}


def test_other_records_of_an_excluded_patient_are_excluded_too():
    m = build_manifest(db([(1, 7.0, 2), (2, 7.0, 5), (3, 8.0, 2)]), {"ecg_image_db": {1}})
    assert m.set_index("record_id")["exclusion_reason"].to_dict() == {
        "00001": "ecg_image_db", "00002": "ecg_image_db_patient", "00003": ""}
