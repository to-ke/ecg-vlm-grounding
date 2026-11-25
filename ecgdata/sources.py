import ast
import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("ECG_DATA", Path(__file__).resolve().parents[1] / "data"))
RAW = DATA / "raw"
PTBXL = RAW / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PTBXL_PLUS = RAW / "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1"
LUDB = RAW / "lobachevsky-university-electrocardiography-database-1.0.1"

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def record_id(ecg_id: int) -> str:
    return f"{ecg_id:05d}"


def load_ptbxl_database(root: Path = PTBXL) -> pd.DataFrame:
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].map(ast.literal_eval)
    db["patient_id"] = db["patient_id"].astype(int)
    return db


def load_superclasses(root: Path = PTBXL) -> pd.Series:
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]["diagnostic_class"]
    db = load_ptbxl_database(root)
    return db["scp_codes"].map(
        lambda codes: frozenset(diagnostic[c] for c in codes if c in diagnostic.index)
    )
