import json
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import contract
from pipeline.contract import Render, signal_to_pixel
from pipeline.validate import validate_paths

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "contract" / "examples"
BROKEN = sorted((EXAMPLES / "broken").glob("E0*.jsonl"))


def codes(path):
    return {i.code.value for i in validate_paths([path])}


def test_valid_examples_have_no_issues():
    assert validate_paths([EXAMPLES / "valid"]) == []


def test_every_rule_has_a_broken_example():
    assert {p.name[:3] for p in BROKEN} == {f"E0{n}" for n in range(1, 10)}


@pytest.mark.parametrize("path", BROKEN, ids=lambda p: p.name)
def test_broken_example_reports_only_its_code(path):
    assert codes(path) == {path.name[:3]}


def test_schema_file_matches_models():
    assert (ROOT / "contract" / "schema.json").read_text() == contract.schema_json()


def _render(h):
    panel = dict(lead="II", t_start_s=2.5, t_end_s=5.0, x0_px=100.0, px_per_s=200.0,
                 baseline_y_px=500.0, px_per_mv=80.0)
    return Render(renderer="r", renderer_version="1", seed=0, paper_speed_mm_s=25.0,
                  gain_mm_per_mv=10.0, panels=[panel], homography=h)


IDENT = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_signal_to_pixel_identity():
    assert signal_to_pixel(_render(IDENT), 0, 3.5, 1.5) == (300.0, 380.0)


def test_signal_to_pixel_translation_shifts_result():
    shifted = [[1, 0, 12], [0, 1, -7], [0, 0, 1]]
    assert signal_to_pixel(_render(shifted), 0, 3.5, 1.5) == (312.0, 373.0)


def _valid_lines():
    return (EXAMPLES / "valid" / "samples.jsonl").read_text().splitlines()


def _write_variant(tmp_path, mutate):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "placeholder.png").write_bytes(
        (EXAMPLES / "images" / "placeholder.png").read_bytes()
    )
    (tmp_path / "valid").mkdir()
    out = tmp_path / "valid" / "samples.jsonl"
    out.write_text("".join(json.dumps(s) + "\n" for s in mutate([json.loads(x) for x in _valid_lines()])))
    return out


def test_group_with_one_member_is_rejected(tmp_path):
    out = _write_variant(tmp_path, lambda ss: [s for s in ss if s["sample_id"] not in ("ptbxl_00005__r0__rate_edited", "ptbxl_00005__r0__rate_control")])
    assert codes(out) == {"E09"}


def test_role_invalid_for_group_kind_is_rejected(tmp_path):
    def flip(ss):
        for s in ss:
            if s["sample_id"] == "ptbxl_00004__r0__amp_pointed":
                s["group"]["role"] = "edited"
        return ss

    assert codes(_write_variant(tmp_path, flip)) == {"E09"}


def test_cli_exit_codes():
    def run(folder):
        return subprocess.run(
            [sys.executable, "-m", "pipeline.validate", str(EXAMPLES / folder)],
            cwd=ROOT, capture_output=True, text=True,
        )

    assert run("valid").returncode == 0
    broken = run("broken")
    assert broken.returncode == 1
    for n in range(1, 10):
        assert f"E0{n}" in broken.stdout


def _edit_answer(sample_id, **changes):
    def edit(ss):
        for s in ss:
            if s["sample_id"] == sample_id:
                s["answer"].update(changes)
        return ss
    return edit


def test_unit_wrong_for_task_with_reasoning_reports_e06(tmp_path):
    edit = _edit_answer("ptbxl_00001__r0__interval_pr", unit="mV")
    assert codes(_write_variant(tmp_path, edit)) == {"E06"}


def test_unit_outside_the_unit_list_fails_schema(tmp_path):
    edit = _edit_answer("ptbxl_00001__r0__interval_pr", unit="s")
    assert codes(_write_variant(tmp_path, edit)) == {"E01"}


def test_interval_without_measure_reports_e06(tmp_path):
    edit = _edit_answer("ptbxl_00001__r0__interval_pr", measure=None)
    assert codes(_write_variant(tmp_path, edit)) == {"E06"}


def test_measure_in_the_wrong_unit_reports_e06(tmp_path):
    edit = _edit_answer("ptbxl_00001__r0__interval_pr", measure="st")
    assert codes(_write_variant(tmp_path, edit)) == {"E06"}


def test_measure_on_a_task_without_one_reports_e06(tmp_path):
    edit = _edit_answer("ptbxl_00003__r0__diagnosis", measure="pr")
    assert codes(_write_variant(tmp_path, edit)) == {"E06"}


def test_target_on_real_scan_without_render_is_rejected(tmp_path):
    def add_target(ss):
        for s in ss:
            if s["render"] is None:
                s["targets"] = [{"kind": "point", "panel": None, "lead": "II", "beat": 1,
                                 "feature": "r_peak", "xy_px": [100.0, 100.0], "signal_ref": None}]
        return ss

    assert "E03" in codes(_write_variant(tmp_path, add_target))
