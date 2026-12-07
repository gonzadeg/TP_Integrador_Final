import json
import sys
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ART = ROOT / "artifacts"

from tpi.data import load_data  # noqa: E402
from tpi.features import SEED  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return load_data()


@pytest.fixture(scope="session")
def split(df):
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=0.2, stratify=df["dropout"], random_state=SEED)


@pytest.fixture(scope="session")
def logit():
    return joblib.load(ART / "modelo_logit_B.joblib")


@pytest.fixture(scope="session")
def causal():
    return json.loads((ART / "causal_results.json").read_text(encoding="utf-8"))
