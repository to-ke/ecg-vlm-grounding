import math

import pandas as pd
import pytest

from pipeline.labels import agree, beats_from_annotations, build_measurements, consistent_beats

NAN = math.nan


@pytest.mark.parametrize(
    "values, tol, want_value, want_algos",
    [
        ({"12sl": 150, "unig": 160, "ecgdeli": 170}, 20, 160, ("12sl", "ecgdeli", "unig")),
        ({"12sl": 150, "unig": 158, "ecgdeli": 270}, 20, 154, ("12sl", "unig")),
        ({"12sl": 150, "unig": 200, "ecgdeli": 270}, 20, None, None),
        ({"12sl": 1.00, "unig": 1.04, "ecgdeli": 1.12}, 0.05, 1.02, ("12sl", "unig")),
        ({"12sl": 1.00, "unig": 1.03, "ecgdeli": 1.05}, 0.05, 1.0267, ("12sl", "ecgdeli", "unig")),
        ({"12sl": 1.00, "unig": 1.20, "ecgdeli": 1.40}, 0.05, None, None),
        ({"12sl": 150, "unig": 170, "ecgdeli": NAN}, 20, 160, ("12sl", "unig")),
        ({"12sl": 150, "unig": NAN, "ecgdeli": NAN}, 20, None, None),
    ],
    ids=["3 agree ms", "2 agree ms", "0 agree ms", "2 agree mV", "3 agree mV", "0 agree mV",
         "2 reported, boundary", "1 reported"],
)
def test_agreement_keeps_or_drops(values, tol, want_value, want_algos):
    hit = agree(values, tol)
    if want_value is None:
        assert hit is None
    else:
        assert hit.value == pytest.approx(want_value, abs=1e-3)
        assert hit.algorithms == want_algos


def test_tightest_pair_wins_when_all_three_do_not_agree():
    hit = agree({"12sl": 100, "unig": 118, "ecgdeli": 130}, 20)
    assert hit.algorithms == ("ecgdeli", "unig")


def test_beats_anchor_on_r_peaks_and_drop_cut_beats():
    fs = 500
    notes = ["t-wave offset", "p-wave onset", "QRS onset", "R peak", "t-wave offset",
             "p-wave onset", "R peak", "t-wave peak", "p-wave onset"]
    samples = [10, 100, 140, 160, 300, 420, 480, 560, 900]
    got = beats_from_annotations(samples, notes, fs)
    assert got == [
        (1, "p_onset", 0.2), (1, "qrs_onset", 0.28), (1, "r_peak", 0.32), (1, "t_offset", 0.6),
        (2, "p_onset", 0.84), (2, "r_peak", 0.96), (2, "t_peak", 1.12),
    ]


def test_qtc_is_bazett_of_agreed_qt_and_rr():
    ids = [1, 2]
    def table(qt, rr):
        return pd.DataFrame({"QT_Int_Global": qt, "RR_Mean_Global": rr}, index=pd.Index(ids, name="ecg_id"))
    tables = {"12sl": table([400, 400], [1000, 1000]), "unig": table([404, 480], [1000, 1000]),
              "ecgdeli": table([NAN, 300], [NAN, 1000])}
    m = build_measurements(tables, ids).set_index(["ecg_id", "measure", "lead"])
    assert m.loc[(1, "qtc", ""), "value"] == pytest.approx(402)
    assert m.loc[(1, "qtc", ""), "algorithms"] == "bazett(qt,rr)"
    assert math.isnan(m.loc[(2, "qtc", ""), "value"])
    assert m.loc[(1, "pr", ""), "n_reported"] == 0


def test_beats_whose_features_run_backwards_by_more_than_20_ms_are_not_consistent():
    rows = []
    for beat, qrs_onset in [(1, 0.290), (2, 0.270), (3, 0.300)]:
        rows += [(1, "II", beat, "p_offset", 0.30), (1, "II", beat, "qrs_onset", qrs_onset), (1, "II", beat, "r_peak", 0.35)]
    df = pd.DataFrame(rows, columns=["ecg_id", "lead", "beat", "feature", "t_s"])
    assert list(consistent_beats(df)) == [(1, "II", 1), (1, "II", 3)]
