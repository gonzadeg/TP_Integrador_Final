"""Integridad del dataset."""


def test_dimensiones(df):
    assert df.shape == (4424, 38)            # 37 columnas originales + dropout
    assert df.isna().sum().sum() == 0


def test_target(df):
    assert set(df["Target"]) == {"Dropout", "Enrolled", "Graduate"}
    assert df["dropout"].sum() == 1421


def test_binarias_y_notas_en_rango(df):
    binarias = ["scholarship", "fees_ok", "debtor", "gender", "displaced", "special_needs", "international"]
    assert df[binarias].isin([0, 1]).all().all()
    assert df[["grade_1s", "grade_2s"]].ge(0).all().all() and df[["grade_1s", "grade_2s"]].le(20).all().all()


def test_nota_cero_equivale_a_ninguna_aprobada(df):
    # Hallazgo de la sección 1.2: la nota es el promedio de las aprobadas; nota 0 <=> 0 aprobadas
    for s in ["1s", "2s"]:
        assert ((df[f"grade_{s}"] == 0) == (df[f"appr_{s}"] == 0)).all()
