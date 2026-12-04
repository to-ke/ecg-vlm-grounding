import argparse
import math
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path

import pandas as pd
import wfdb

from pipeline.contract import MEASURES, Measure, Unit
from pipeline.sources import DATA, LEADS, PTBXL, PTBXL_PLUS, SUPERCLASSES, load_superclasses

ALGORITHMS = ("12sl", "unig", "ecgdeli")
TOLERANCE = {Unit.ms: 20.0, Unit.mV: 0.05}
FLOAT_SLACK = 1e-9
GLOBAL_FEATURES = {
    Measure.rr: "RR_Mean_Global",
    Measure.pr: "PR_Int_Global",
    Measure.qrs: "QRS_Dur_Global",
    Measure.qt: "QT_Int_Global",
}
LEAD_FEATURES = {
    Measure.p_amp: "P_Amp_{}",
    Measure.r_amp: "R_Amp_{}",
    Measure.s_amp: "S_Amp_{}",
    Measure.t_amp: "T_Amp_{}",
    Measure.st: "ST_Amp_{}",
}
GLOBAL_LEAD = ""
BAZETT = "bazett(qt,rr)"
RETENTION_FLOOR = 0.5


@dataclass(frozen=True)
class Agreement:
    value: float
    algorithms: tuple[str, ...]


def agree(values: Mapping[str, float], tol: float) -> Agreement | None:
    present = {a: v for a, v in values.items() if v is not None and not math.isnan(v)}
    for size in (3, 2):
        groups = []
        for combo in combinations(sorted(present), size):
            xs = [present[a] for a in combo]
            spread = max(xs) - min(xs)
            if spread <= tol + FLOAT_SLACK:
                groups.append((spread, combo, xs))
        if groups:
            _, combo, xs = min(groups)
            return Agreement(sum(xs) / len(xs), combo)
    return None


def feature_columns() -> list[tuple[Measure, str, str]]:
    cols = [(m, GLOBAL_LEAD, c) for m, c in GLOBAL_FEATURES.items()]
    cols += [(m, lead, c.format(lead)) for m, c in LEAD_FEATURES.items() for lead in LEADS]
    return cols


def load_features(root: Path = PTBXL_PLUS) -> dict[str, pd.DataFrame]:
    wanted = {c for _, _, c in feature_columns()} | {"ecg_id"}
    return {
        a: pd.read_csv(root / "features" / f"{a}_features.csv", usecols=lambda c: c in wanted).set_index("ecg_id")
        for a in ALGORITHMS
    }


def build_measurements(tables: Mapping[str, pd.DataFrame], ecg_ids) -> pd.DataFrame:
    rows = []
    for measure, lead, col in feature_columns():
        tol = TOLERANCE[MEASURES[measure].unit]
        series = {a: t[col] for a, t in tables.items() if col in t.columns}
        for ecg_id in ecg_ids:
            values = {a: s.get(ecg_id, math.nan) for a, s in series.items()}
            n_reported = sum(not math.isnan(v) for v in values.values())
            hit = agree(values, tol)
            rows.append((ecg_id, measure.value, lead, n_reported,
                         hit.value if hit else math.nan, ";".join(hit.algorithms) if hit else ""))
    out = pd.DataFrame(rows, columns=["ecg_id", "measure", "lead", "n_reported", "value", "algorithms"])
    return pd.concat([out, _bazett_qtc(out)], ignore_index=True)


def _bazett_qtc(m: pd.DataFrame) -> pd.DataFrame:
    wide = m[m["lead"] == GLOBAL_LEAD].pivot(index="ecg_id", columns="measure", values="value")
    qtc = wide[Measure.qt.value] / (wide[Measure.rr.value] / 1000) ** 0.5
    return pd.DataFrame({
        "ecg_id": qtc.index,
        "measure": Measure.qtc.value,
        "lead": GLOBAL_LEAD,
        "n_reported": 0,
        "value": qtc.values,
        "algorithms": [BAZETT if not math.isnan(v) else "" for v in qtc.values],
    })


def retention(m: pd.DataFrame, superclasses: pd.Series) -> pd.DataFrame:
    m = m.assign(kept=m["value"].notna())
    rows = [("all", meas, g["kept"].mean(), len(g)) for meas, g in m.groupby("measure")]
    for sc in SUPERCLASSES:
        ids = superclasses.index[superclasses.map(lambda s: sc in s)]
        sub = m[m["ecg_id"].isin(ids)]
        rows += [(sc, meas, g["kept"].mean(), len(g)) for meas, g in sub.groupby("measure")]
    out = pd.DataFrame(rows, columns=["superclass", "measure", "retention", "n"])
    out["flag_below_floor"] = out["retention"] < RETENTION_FLOOR
    return out


class Joins(Enum):
    next_r_peak = "next_r_peak"
    is_r_peak = "is_r_peak"
    previous_r_peak = "previous_r_peak"


FIDUCIALS = {
    "p-wave onset": ("p_onset", Joins.next_r_peak),
    "p-wave peak": ("p_peak", Joins.next_r_peak),
    "p-wave offset": ("p_offset", Joins.next_r_peak),
    "QRS onset": ("qrs_onset", Joins.next_r_peak),
    "Q peak": ("q_peak", Joins.next_r_peak),
    "R peak": ("r_peak", Joins.is_r_peak),
    "S peak": ("s_peak", Joins.previous_r_peak),
    "QRS offset": ("qrs_offset", Joins.previous_r_peak),
    "L point (for STEMI)": ("l_point", Joins.previous_r_peak),
    "t-wave onset": ("t_onset", Joins.previous_r_peak),
    "t-wave peak": ("t_peak", Joins.previous_r_peak),
    "t-wave offset": ("t_offset", Joins.previous_r_peak),
}


def beats_from_annotations(samples, notes, fs: float) -> list[tuple[int, str, float]]:
    points = sorted((int(s), FIDUCIALS[n]) for s, n in zip(samples, notes) if n in FIDUCIALS)
    r_peaks = [s for s, (_, side) in points if side is Joins.is_r_peak]
    out = []
    for s, (feature, side) in points:
        if side is Joins.is_r_peak:
            beat = r_peaks.index(s) + 1
        elif side is Joins.next_r_peak:
            beat = next((i + 1 for i, r in enumerate(r_peaks) if r >= s), None)
        else:
            beat = next((len(r_peaks) - i for i, r in enumerate(reversed(r_peaks)) if r <= s), None)
        if beat is not None:
            out.append((beat, feature, s / fs))
    return out


FIDUCIAL_ORDER = tuple(feature for feature, _ in FIDUCIALS.values())
ORDER_SLACK_S = 0.020


def consistent_beats(fiducials: pd.DataFrame, slack_s: float = ORDER_SLACK_S) -> pd.Index:
    wide = fiducials.pivot_table(index=["ecg_id", "lead", "beat"], columns="feature", values="t_s")
    wide = wide[[f for f in FIDUCIAL_ORDER if f in wide.columns]]
    backwards = (-wide.diff(axis=1).iloc[:, 1:]).fillna(0)
    return wide.index[(backwards <= slack_s).all(axis=1)]

def fiducial_path(ecg_id: int, lead: str, root: Path = PTBXL_PLUS) -> Path:
    return root / "fiducial_points" / "ecgdeli" / f"{ecg_id // 1000 * 1000:05d}" / f"{ecg_id:05d}_points_lead_{lead}"


def load_fiducials(ecg_id: int, root: Path = PTBXL_PLUS) -> pd.DataFrame:
    rows = []
    for lead in LEADS:
        path = fiducial_path(ecg_id, lead, root)
        if not path.with_suffix(".atr").exists():
            continue
        ann = wfdb.rdann(str(path), "atr")
        rows += [(ecg_id, lead, b, f, t) for b, f, t in beats_from_annotations(ann.sample, ann.aux_note, ann.fs)]
    return pd.DataFrame(rows, columns=["ecg_id", "lead", "beat", "feature", "t_s"])


def _fiducial_shard(args) -> tuple[int, int, int]:
    start, ecg_ids, out_dir = args
    frames = [load_fiducials(i) for i in ecg_ids]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df.to_parquet(out_dir / f"{start:05d}.parquet", index=False)
    return start, sum(len(f) > 0 for f in frames), len(df)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the agreed measurement table and ECGDeli fiducials.")
    ap.add_argument("--out", type=Path, default=DATA / "labels")
    ap.add_argument("--skip-fiducials", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    superclasses = load_superclasses(PTBXL)
    m = build_measurements(load_features(), superclasses.index)
    m.to_parquet(args.out / "measurements.parquet", index=False)
    r = retention(m, superclasses)
    r.to_csv(args.out / "retention.csv", index=False)
    print(r.pivot(index="measure", columns="superclass", values="retention").round(3).to_string())
    print("flagged below", RETENTION_FLOOR, ":", r[r.flag_below_floor][["superclass", "measure"]].values.tolist())

    if not args.skip_fiducials:
        fid_dir = args.out / "fiducials"
        fid_dir.mkdir(exist_ok=True)
        ids = sorted(superclasses.index)
        shards = [(s, [i for i in ids if s <= i < s + 1000], fid_dir) for s in range(0, max(ids) + 1, 1000)]
        with ProcessPoolExecutor() as pool:
            done = list(pool.map(_fiducial_shard, shards))
        print("fiducials: records with files", sum(d[1] for d in done), "of", len(ids), "rows", sum(d[2] for d in done))


if __name__ == "__main__":
    main()
