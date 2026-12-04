import json
from pathlib import Path

import pytest

from pipeline.contract import Sample
from pipeline.gemini import cache_key, generate, reasoning_problems, rephrase_problems, with_gemini

VALID = Path(__file__).resolve().parents[2] / "contract" / "examples" / "valid" / "samples.jsonl"
SAMPLES = {s.sample_id: s for s in (Sample.model_validate_json(l) for l in VALID.read_text(encoding="utf-8").splitlines())}

TEMPLATE = "Draw a box around the QRS complex of beat 2 in lead V1."
STEPS_TEMPLATE = "Is the PR interval at least 200 ms in lead II?"


@pytest.mark.parametrize("candidate", [
    "Box the QRS complex of beat 2 in lead V1.",
    "In lead V1, put a box around the QRS complex of beat 2.",
])
def test_clean_rephrasings_pass(candidate):
    assert rephrase_problems(TEMPLATE, candidate) == []


@pytest.mark.parametrize("candidate, broken", [
    ("Box the QRS complex of beat 3 in lead V1.", "beats"),
    ("Box the QRS complex of beat 2 in lead V2.", "leads"),
    ("Box the QRS complex of the second beat in lead aVL.", "leads"),
    ("Box the QRS complex in lead V1.", "beats"),
])
def test_rephrasings_with_wrong_lead_or_beat_fail(candidate, broken):
    assert any(p.startswith(broken) for p in rephrase_problems(TEMPLATE, candidate))


@pytest.mark.parametrize("candidate", [
    "Is the PR interval at least 220 ms in lead II?",
    "Is the PR interval at least 200 mV in lead II?",
    "Is the PR interval at least 2 small boxes, 200 ms, in lead II?",
])
def test_rephrasings_with_wrong_number_or_unit_fail(candidate):
    assert rephrase_problems(STEPS_TEMPLATE, candidate)


INTERVAL = SAMPLES["ptbxl_00001__r0__interval_pr"]
TRUE = [(160.0, "ms"), (120.0, "ms"), (200.0, "ms")]


def test_clean_reasoning_passes():
    text = "In lead II the P wave starts 4 small boxes before the QRS onset, so the PR interval is 160 ms."
    assert reasoning_problems(INTERVAL, text, TRUE) == []


@pytest.mark.parametrize("text, broken", [
    ("In lead II the PR interval is 170 ms.", "170"),
    ("In lead II the PR interval is 160 mV.", "the answer"),
    ("In lead V3 the PR interval is 160 ms.", "leads"),
    ("At beat 4 in lead II the PR interval is 160 ms.", "beats"),
    ("The PR interval is 160 ms, and the QRS lasts 95 ms.", "95"),
])
def test_corrupted_reasoning_fails(text, broken):
    assert any(broken in p for p in reasoning_problems(INTERVAL, text, TRUE))


def test_cached_answers_need_no_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("pipeline.gemini.dotenv_value", lambda name: None)
    path = tmp_path / "rephrase" / f"{cache_key('rephrase', 'hello')}.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"text": "cached"}), encoding="utf-8")
    assert generate("rephrase", "hello", cache=tmp_path) == "cached"
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        generate("rephrase", "not cached", cache=tmp_path)


def test_reasoning_may_use_question_numbers_the_answer_lead_and_the_rate_constant():
    rate = SAMPLES["ptbxl_00005__r0__rate_original"]
    assert reasoning_problems(rate, "60,000 ms divided by an RR interval of 800 ms gives 75 bpm.", [(800.0, "ms")]) == []
    cmp = SAMPLES["ptbxl_00007__r0__cmp_qrs"]
    assert reasoning_problems(cmp, "In lead V1 the QRS lasts 104 ms, under 120 ms, so no.", [(104.0, "ms")]) == []
    layout = SAMPLES["ecgdb_scan_0001__layout"]
    assert reasoning_problems(layout, "The long strip at the bottom is lead II.", []) == []


def test_thousands_separators_do_not_hide_an_invented_number():
    rate = SAMPLES["ptbxl_00005__r0__rate_original"]
    assert reasoning_problems(rate, "1,200 ms per beat gives 75 bpm.", [(800.0, "ms")])


def test_reasoning_may_name_a_lead_to_read_when_the_question_names_none():
    rate = SAMPLES["ptbxl_00005__r0__rate_original"]
    assert reasoning_problems(rate, "In lead II, 60,000 ms over an RR interval of 800 ms gives 75 bpm.", [(800.0, "ms")]) == []


def test_gemini_variants_of_a_group_member_stand_alone():
    member = SAMPLES["ptbxl_00004__r0__amp_plain"]
    result = {"rephrase": member.question.text, "rephrase_problems": [], "reasoning": "x", "reasoning_problems": []}
    variants = with_gemini(member, result)
    assert len(variants) == 2 and all(v.group is None for v in variants)


def test_small_box_counts_must_match_a_true_measurement():
    interval = SAMPLES["ptbxl_00001__r0__interval_pr"]
    assert reasoning_problems(interval, "In lead II it spans four small boxes, so the PR interval is 160 ms.", TRUE) == []
    assert reasoning_problems(interval, "In lead II it spans 4 small boxes, so the PR interval is 160 ms.", TRUE) == []
    bad = reasoning_problems(interval, "In lead II it spans two small boxes, so the PR interval is 160 ms.", TRUE)
    assert any("small boxes" in p for p in bad)
