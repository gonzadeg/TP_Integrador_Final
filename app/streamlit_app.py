"""Web App del TP Integrador: exploración, predicción del abandono y simulación del efecto de la beca.

Primera versión funcional ("tracer bullet"): usa los artefactos que genera el notebook en /artifacts.
Ejecutar localmente desde la raíz del repo:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tpi.data import download_data, load_data  # noqa: E402
from tpi.features import COURSES  # noqa: E402

ART = ROOT / "artifacts"
COLORES = {"Graduate": "tab:green", "Enrolled": "tab:orange", "Dropout": "tab:red"}

st.set_page_config(page_title="Abandono universitario y becas", layout="wide")


@st.cache_data
def cargar_datos():
    download_data()
    return load_data()


@st.cache_resource
def cargar_modelos():
    return joblib.load(ART / "modelo_logit_B.joblib"), joblib.load(ART / "pca_train.joblib")


@st.cache_data
def cargar_causal():
    res = json.loads((ART / "causal_results.json").read_text(encoding="utf-8"))
    return res, pd.read_csv(ART / "cate_grid.csv")


df = cargar_datos()
logit, pca = cargar_modelos()
res, grid = cargar_causal()

st.title("Abandono universitario y becas")
st.caption("TP Integrador EAyMR 2026 (UCA) · Datos: *Predict Students' Dropout and Academic Success* (UCI 697), "
           "Instituto Politécnico de Portalegre, ingresantes 2008/09 a 2018/19.")

tab1, tab2, tab3 = st.tabs(["1. Exploración", "2. Predicción del abandono", "3. Simulación de la beca"])

# ------------------------------------------------------------------ 1. Exploración
with tab1:
    c1, c2, c3 = st.columns(3)
    estados = c1.multiselect("Situación final", ["Graduate", "Enrolled", "Dropout"], default=["Graduate", "Enrolled", "Dropout"])
    edad = c2.slider("Edad al ingreso", int(df.age.min()), int(df.age.max()), (int(df.age.min()), int(df.age.max())))
    beca = c3.selectbox("Beca", ["Todos", "Con beca", "Sin beca"])
    f = df[df.Target.isin(estados) & df.age.between(*edad)]
    if beca != "Todos":
        f = f[f.scholarship == (1 if beca == "Con beca" else 0)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Estudiantes", f"{len(f):,}".replace(",", "."))
    m2.metric("Tasa de abandono", f"{f.dropout.mean():.1%}" if len(f) else "–")
    m3.metric("Con beca", f"{f.scholarship.mean():.1%}" if len(f) else "–")

    if len(f) > 0:
        g1, g2 = st.columns(2)
        Z = pca["pca"].transform(pca["scaler"].transform(f[pca["cols"]]))
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for tg in estados:
            m = (f.Target == tg).values
            ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=.45, c=COLORES[tg], label=tg)
        ax.set(title="Proyección en las dos primeras componentes principales", xlabel="PC1 (volumen de actividad académica)",
               ylabel="PC2 (calidad del rendimiento)")
        ax.legend()
        g1.pyplot(fig)

        opciones = ["admission_grade", "age", "appr_1s", "grade_1s", "enr_1s", "prev_grade", "unemployment"]
        var = g2.selectbox("Variable a inspeccionar", opciones)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for tg in estados:
            ax.hist(f.loc[f.Target == tg, var], bins=30, alpha=.5, color=COLORES[tg], label=tg, density=True)
        ax.set(title=f"Distribución de {var} por situación final", xlabel=var, ylabel="Densidad")
        ax.legend()
        g2.pyplot(fig)

# ------------------------------------------------------------------ 2. Predicción
with tab2:
    st.markdown("Modelo: **regresión logística** del escenario B (información disponible al terminar el 1er semestre). "
                "Sus probabilidades están bien calibradas en Test (Brier 0,113; ver sección 3.2 del notebook).")
    feats = logit["features"]
    perfil = df[feats].mode().iloc[0].copy()                      # perfil de referencia: valor más frecuente
    for c in df[feats].select_dtypes("number").columns:
        if df[c].nunique() > 10:
            perfil[c] = df[c].median()

    c1, c2, c3 = st.columns(3)
    curso = c1.selectbox("Carrera", sorted(df.Course.unique()), format_func=lambda k: COURSES.get(k, str(k)),
                         index=sorted(df.Course.unique()).index(int(perfil["Course"])))
    perfil["Course"] = curso
    perfil["age"] = c1.number_input("Edad al ingreso", 17, 70, int(perfil["age"]))
    perfil["gender"] = 1 if c1.radio("Género", ["Mujer", "Varón"], horizontal=True) == "Varón" else 0
    perfil["scholarship"] = 1 if c2.radio("¿Tiene beca?", ["No", "Sí"], horizontal=True) == "Sí" else 0
    perfil["admission_grade"] = c2.slider("Nota de admisión", 95.0, 190.0, float(perfil["admission_grade"]))
    perfil["enr_1s"] = c3.number_input("Materias inscriptas (1er sem.)", 0, 26, int(perfil["enr_1s"]))
    perfil["eval_1s"] = c3.number_input("Evaluaciones rendidas (1er sem.)", 0, 45, int(perfil["eval_1s"]))
    perfil["appr_1s"] = c3.number_input("Materias aprobadas (1er sem.)", 0, 26, min(int(perfil["appr_1s"]), int(perfil["enr_1s"])))
    perfil["grade_1s"] = c2.slider("Nota promedio de las aprobadas (1er sem.)", 0.0, 20.0,
                                   float(perfil["grade_1s"]) if perfil["appr_1s"] > 0 else 0.0)

    X1 = pd.DataFrame([perfil])[feats]
    pipe = logit["modelo"]
    p = pipe.predict_proba(X1)[0, 1]
    st.metric("Probabilidad estimada de abandono", f"{p:.1%}", help="Asociación predictiva, no efecto causal.")

    # Explicación del caso: contribución de cada variable al log-odds respecto del alumno promedio de la muestra
    prep, coef = pipe.named_steps["p"], pipe.named_steps["m"].coef_[0]
    dense = lambda a: a.toarray() if hasattr(a, "toarray") else np.asarray(a)  # noqa: E731
    xc, xm = dense(prep.transform(X1))[0], dense(prep.transform(df[feats])).mean(axis=0)
    nombres = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    orig = [next((c for c in ["Course", "Marital status", "Application mode", "Previous qualification",
                              "Mother's qualification", "Father's qualification"] if n.startswith(c + "_")), n) for n in nombres]
    contrib = pd.Series((xc - xm) * coef, index=orig).groupby(level=0).sum()
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(top.index, top.values, color=["tab:red" if v > 0 else "tab:green" for v in top.values])
    ax.axvline(0, c="k", lw=.8)
    ax.set(title="Qué empuja la predicción de este caso (vs. el alumno promedio)", xlabel="Contribución al log-odds de abandono")
    st.pyplot(fig)
    st.caption("Rojo: aumenta el riesgo estimado; verde: lo reduce. Son contribuciones predictivas del modelo, no palancas causales.")

# ------------------------------------------------------------------ 3. Simulación causal
with tab3:
    ate = {r["Estimador"]: r for r in res["ate_tabla"]}
    aipw = ate["LinearDRLearner (AIPW)"]
    st.markdown("**Pregunta:** ¿cuánto cambiaría la probabilidad de abandono si se otorgara una beca, *do(T = 1)*, "
                "frente a no otorgarla, *do(T = 0)*? Válido solo bajo los supuestos de identificación del notebook (sección 4.0).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Efecto promedio (ATE, AIPW)", f"{aipw['ATE (pp)']:.1f} pp", help="Puntos porcentuales de probabilidad de abandono")
    c2.metric("IC 95 %", f"[{aipw['IC95 inf']:.1f}; {aipw['IC95 sup']:.1f}] pp")
    c3.metric("Diferencia cruda (sin ajustar)", f"{ate['Diferencia cruda (no ajustada)']['ATE (pp)']:.1f} pp")

    st.subheader("Semáforo de refutaciones (DoWhy)")
    cols = st.columns(3)
    for col, r in zip(cols, res["refutaciones"]):
        txt = f"**{r['Refutador']}**  \nEfecto original {r['Efecto original']:.2f} → refutado {r['Efecto refutado']:.2f}"
        (col.success if r["Aprobado"] else col.error)(txt + ("  \nAprobado" if r["Aprobado"] else "  \nNo aprobado"))
    st.caption(f"Robustness value: {res['robustness_value']['RV_1']:.2f}. Un confusor no observado con R² parcial menor a ese valor "
               "con la beca y con el abandono no alcanzaría para anular el efecto.")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("DAG causal")
        con_u = st.checkbox("Mostrar el confusor no observado U", value=True)
        G = nx.DiGraph([tuple(e) for e in res["dag_conceptual"] if con_u or "U" not in e])
        pos = {"Z": (0, 1), "U": (2, 1.6), "T": (0, 0), "M": (1.5, .5), "Y": (3, 0), "C": (1.5, -.8)}
        etiquetas = {"Z": "Z\nbasales", "U": "U\nno obs.", "T": "T\nbeca", "M": "M\nrend. 1er sem.", "Y": "Y\nabandono", "C": "C\ncuotas"}
        fig, ax = plt.subplots(figsize=(6, 4))
        nx.draw_networkx(G, pos={n: pos[n] for n in G}, labels={n: etiquetas[n] for n in G}, node_size=2300, font_size=8,
                         node_color=["#f4cccc" if n == "U" else "#cfe2f3" for n in G], arrowsize=18, ax=ax)
        ax.axis("off")
        st.pyplot(fig)
    with g2:
        st.subheader("Efecto según el perfil (CATE)")
        a = st.slider("Edad", int(grid.age.min()), int(grid.age.max()), 20)
        n_adm = st.select_slider("Nota de admisión", sorted(grid.admission_grade.unique()), value=125.0)
        gen = 1 if st.radio("Género ", ["Mujer", "Varón"], horizontal=True) == "Varón" else 0
        cur = grid[(grid.admission_grade == n_adm) & (grid.gender == gen)].sort_values("age")
        fila = cur[cur.age == a].iloc[0]
        st.metric("CATE del perfil", f"{fila.cate:.1f} pp", help=f"IC 95 %: [{fila.ic_inf:.1f}; {fila.ic_sup:.1f}]")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(cur.age, cur.cate, c="tab:blue")
        ax.fill_between(cur.age, cur.ic_inf, cur.ic_sup, alpha=.2)
        ax.scatter([a], [fila.cate], c="tab:red", zorder=3)
        ax.axhline(0, c="k", ls="--", lw=.8)
        ax.axhline(aipw["ATE (pp)"], c="tab:red", ls=":", lw=1, label="ATE")
        ax.set(title="CATE según la edad (resto del perfil fijo)", xlabel="Edad", ylabel="Efecto sobre P(abandono), pp")
        ax.legend()
        st.pyplot(fig)
        if a > 25:
            st.warning("Hay pocos becarios mayores de 25 años: en esta zona la estimación es en buena parte extrapolación.")

    st.subheader("Simulación de una política")
    n_becas = st.number_input("Cantidad de becas a otorgar a estudiantes con este perfil", 1, 5000, 100)
    st.write(f"Abandonos evitados esperados: **{n_becas * -fila.cate / 100:.0f}** "
             f"(IC 95 %: {n_becas * -fila.ic_sup / 100:.0f} a {n_becas * -fila.ic_inf / 100:.0f}), "
             "bajo los supuestos de identificación. No incluye costos: no es un análisis de costo-efectividad.")
