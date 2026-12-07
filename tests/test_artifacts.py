"""Los artefactos serializados cargan y reproducen los resultados del notebook."""
import numpy as np
import pandas as pd
from conftest import ART
from sklearn.metrics import roc_auc_score


def test_logit_predice_probabilidades(logit, split):
    _, te = split
    p = logit["modelo"].predict_proba(te[logit["features"]])[:, 1]
    assert p.shape == (len(te),) and ((p >= 0) & (p <= 1)).all()


def test_logit_reproduce_auc_del_notebook(logit, split):
    _, te = split
    p = logit["modelo"].predict_proba(te[logit["features"]])[:, 1]
    assert abs(roc_auc_score(te["dropout"], p) - 0.891) < 0.005


def test_ate_protector_con_ic_que_excluye_cero(causal):
    filas = {r["Estimador"]: r for r in causal["ate_tabla"]}
    for nombre in ["Regresión, ajuste Z (HC3)", "IPW estabilizado (bootstrap)", "LinearDRLearner (AIPW)"]:
        r = filas[nombre]
        assert r["IC95 inf"] < r["ATE (pp)"] < r["IC95 sup"] < 0


def test_refutaciones_aprobadas(causal):
    assert len(causal["refutaciones"]) == 3
    assert all(r["Aprobado"] for r in causal["refutaciones"])


def test_grilla_cate(causal):
    g = pd.read_csv(ART / "cate_grid.csv")
    assert list(g.columns) == ["age", "admission_grade", "gender", "cate", "ic_inf", "ic_sup"]
    assert g.notna().all().all() and (g["ic_inf"] <= g["cate"]).all() and (g["cate"] <= g["ic_sup"]).all()
    assert np.isfinite(causal["robustness_value"]["RV_1"])
