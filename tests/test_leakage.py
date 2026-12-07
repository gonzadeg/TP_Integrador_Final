"""Controles de fuga de datos (data leakage)."""
import joblib
import numpy as np
from conftest import ART

from tpi.features import POST_B, SCENARIOS


def test_particion_disjunta_y_estratificada(split, df):
    tr, te = split
    assert len(tr) + len(te) == len(df)
    assert set(tr.index).isdisjoint(te.index)
    assert abs(tr["dropout"].mean() - te["dropout"].mean()) < 0.01


def test_modelo_b_sin_variables_posteriores(logit):
    # El modelo prospectivo (escenario B) no puede usar información del 2º semestre, cuotas/deuda ni el target
    assert not set(logit["features"]) & set(POST_B)
    assert not set(SCENARIOS["B"]) & set(POST_B)


def test_pca_ajustado_solo_en_train(split):
    tr, _ = split
    pca = joblib.load(ART / "pca_train.joblib")
    assert np.allclose(pca["scaler"].mean_, tr[pca["cols"]].mean().values)


def test_z_causal_sin_mediadores_ni_colliders(causal):
    z = set(causal["Z"])
    assert not z & set(causal["M"] + causal["C"] + ["T", "Y", "Y100"])
    assert not any(c.endswith("_2s") for c in z)
