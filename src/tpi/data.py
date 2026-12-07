"""Descarga y carga del dataset UCI 697 con los mismos nombres de columnas que usa el notebook."""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "data.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"


def _rename_map() -> dict[str, str]:
    ren = {"Admission grade": "admission_grade", "Previous qualification (grade)": "prev_grade", "Age at enrollment": "age",
           "Scholarship holder": "scholarship", "Tuition fees up to date": "fees_ok", "Debtor": "debtor", "Gender": "gender",
           "Displaced": "displaced", "Educational special needs": "special_needs", "International": "international",
           "Unemployment rate": "unemployment", "Inflation rate": "inflation", "GDP": "gdp"}
    for s, n in [("1st", "1s"), ("2nd", "2s")]:
        for k, v in [("credited", "cred"), ("enrolled", "enr"), ("evaluations", "eval"), ("approved", "appr"),
                     ("grade", "grade"), ("without evaluations", "noeval")]:
            ren[f"Curricular units {s} sem ({k})"] = f"{v}_{n}"
    return ren


RENAME = _rename_map()


def download_data(path: Path = DATA_PATH) -> Path:
    """Descarga el CSV desde UCI si todavía no existe."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / "dataset.zip"
    urllib.request.urlretrieve(UCI_URL, tmp)
    with zipfile.ZipFile(tmp) as zf:
        csv = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(csv) as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    tmp.unlink()
    return path


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Lee el CSV (separador ';'), limpia los nombres, renombra y agrega `dropout` (1 si Target == 'Dropout')."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]   # "Daytime/evening attendance" trae un tab
    df = df.rename(columns=RENAME)
    df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df
