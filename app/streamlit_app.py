"""Web App del TP Integrador: exploración, predicción del abandono y efecto de la beca.

Usa los artefactos que genera el notebook en /artifacts.
Ejecutar localmente desde la raíz del repo:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tpi.data import download_data, load_data  # noqa: E402
from tpi.features import CAT_COLS, COURSES  # noqa: E402

ART = ROOT / "artifacts"

# ------------------------------------------------------------------ estilo
# Paleta categórica validada (colorblind-safe para 3 categorías). Orden fijo por entidad.
COLOR = {"Graduate": "#257de0", "Dropout": "#f47230", "Enrolled": "#00b894"}
ESTADO = {"Graduate": "Se graduó", "Enrolled": "Sigue inscripto", "Dropout": "Abandonó"}
SUBE, BAJA = "#f47230", "#257de0"          # contribución que sube / baja el riesgo
TEXTO, TEXTO_2, GRILLA, EJE = "#24221e", "#6b665d", "#ebe5d8", "#cdc4b2"
TARJETA, BORDE = "#fdfbf6", "#e6dece"   # fondo crudo (config.toml) con tarjetas un tono más claras

NOMBRE = {
    "admission_grade": "Nota de admisión", "prev_grade": "Nota del secundario", "age": "Edad al ingreso",
    "gender": "Género", "scholarship": "Beca", "displaced": "Desplazado de su ciudad", "special_needs": "Necesidades especiales",
    "international": "Estudiante internacional", "unemployment": "Desempleo", "inflation": "Inflación", "gdp": "PBI",
    "Application order": "Orden de preferencia de la carrera", "Daytime/evening attendance": "Turno",
    "cred_1s": "Materias convalidadas", "enr_1s": "Materias inscriptas", "eval_1s": "Evaluaciones rendidas",
    "appr_1s": "Materias aprobadas", "grade_1s": "Nota promedio", "noeval_1s": "Materias sin evaluación",
    "Course": "Carrera", "Marital status": "Estado civil", "Application mode": "Modo de ingreso",
    "Previous qualification": "Estudios previos", "Mother's qualification": "Estudios de la madre",
    "Father's qualification": "Estudios del padre",
}
ESTADO_CIVIL = {1: "Soltero/a", 2: "Casado/a", 3: "Viudo/a", 4: "Divorciado/a", 5: "Unión de hecho", 6: "Separado/a"}
NOCTURNAS = {8014, 9991}   # únicas carreras de turno noche


def estilo(fig, titulo=None, alto=380):
    fig.update_layout(
        template="simple_white", height=alto, margin=dict(l=8, r=8, t=56 if titulo else 12, b=8),
        title=dict(text=titulo, x=0, xanchor="left", font=dict(size=15, color=TEXTO)) if titulo else None,
        font=dict(size=13, color=TEXTO), hoverlabel=dict(bgcolor=TARJETA, bordercolor=BORDE, font_size=13),
        legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", title=None),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, linecolor=EJE, tickcolor=EJE, title_font=dict(color=TEXTO_2))
    fig.update_yaxes(showgrid=True, gridcolor=GRILLA, linecolor=EJE, tickcolor=EJE, title_font=dict(color=TEXTO_2))
    return fig


st.set_page_config(page_title="Abandono universitario y becas", layout="wide")
st.markdown("""
<style>
  .block-container {max-width: 1150px; padding-top: 2.2rem;}
  .intro {color: #6b665d; font-size: 1rem; margin: -0.4rem 0 1.4rem 0;}
  .seccion {color: #6b665d; font-size: 0.95rem; margin: 0.2rem 0 1rem 0;}
  [data-testid="stMetric"] {background: %s; border: 1px solid %s; border-radius: 10px; padding: 0.85rem 1.1rem;}
  [data-testid="stMetricValue"] {font-size: 1.8rem;}
  div[class*="st-key-tarjeta"] {background: %s;}
  div[class*="st-key-tarjeta"] [data-testid="stMetric"] {border: none; background: transparent; padding: 0;}
  h5 {padding-top: 0 !important; margin-bottom: 0.3rem;}
</style>""" % (TARJETA, BORDE, TARJETA), unsafe_allow_html=True)
CONFIG = {"displayModeBar": False}


_n_tarjeta = iter(range(1000))


def tarjeta(alto="content"):
    """Contenedor con borde y fondo un tono más claro: separa visualmente cada bloque."""
    return st.container(border=True, height=alto, key=f"tarjeta{next(_n_tarjeta)}")


@st.cache_data
def cargar_datos():
    download_data()
    return load_data()


@st.cache_resource
def cargar_modelos():
    return joblib.load(ART / "modelo_logit_B.joblib"), joblib.load(ART / "pca_train.joblib")


@st.cache_data
def cargar_causal():
    return json.loads((ART / "causal_results.json").read_text(encoding="utf-8")), pd.read_csv(ART / "cate_grid.csv")


df = cargar_datos()
logit, pca = cargar_modelos()
res, grilla = cargar_causal()
tasa_global = df.dropout.mean()

st.title("Abandono universitario y becas")
st.markdown(
    "<p class='intro'>Abandono estudiantil en el Instituto Politécnico de Portalegre (Portugal): "
    "¿Quiénes están en riesgo y cuánto ayudan las becas?</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Exploración", "Riesgo de abandono", "Efecto de la beca"])

# ================================================================== 1. Exploración
with tab1:
    st.markdown("<p class='seccion'>Cómo son los estudiantes según cómo terminaron su carrera.</p>", unsafe_allow_html=True)
    with tarjeta():
        f1, f2, f3 = st.columns([2.6, 2, 1.2])
        estados = f1.multiselect("Situación al final de la carrera", list(ESTADO), default=list(ESTADO), format_func=ESTADO.get)
        edad = f2.slider("Edad al ingreso", int(df.age.min()), int(df.age.max()), (int(df.age.min()), int(df.age.max())))
        beca = f3.radio("¿Tiene beca?", ["Todos", "Sí", "No"], horizontal=True)
    f = df[df.Target.isin(estados) & df.age.between(*edad)]
    if beca != "Todos":
        f = f[f.scholarship == (1 if beca == "Sí" else 0)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Estudiantes", f"{len(f):,}".replace(",", "."))
    m2.metric("Abandonaron", f"{f.dropout.mean():.0%}" if len(f) else "–")
    m3.metric("Tienen beca", f"{f.scholarship.mean():.0%}" if len(f) else "–")

    if len(f) == 0:
        st.info("No hay estudiantes con esos filtros.")
    else:
        g1, g2 = st.columns(2)
        with g1, tarjeta("stretch"):
            opciones = ["appr_1s", "grade_1s", "admission_grade", "age", "enr_1s", "prev_grade"]
            var = st.selectbox("Variable", opciones, format_func=lambda v: NOMBRE[v] + (" (1er semestre)" if v.endswith("_1s") else ""))
            fig = go.Figure()
            for e in [e for e in ESTADO if e in estados]:
                fig.add_trace(go.Box(x=f.loc[f.Target == e, var], name=ESTADO[e], marker_color=COLOR[e], line_width=1.5,
                                     boxmean=True, hovertemplate="%{x}<extra>" + ESTADO[e] + "</extra>"))
            estilo(fig, f"{NOMBRE[var]} según la situación final", alto=360)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=NOMBRE[var], showgrid=True, gridcolor=GRILLA)
            fig.update_yaxes(showgrid=False, autorange="reversed")
            st.plotly_chart(fig, width="stretch", config=CONFIG)
            st.caption("La caja abarca al 50 % central del grupo; la línea es la mediana y la línea punteada, el promedio.")
        with g2, tarjeta("stretch"):
            Z = pca["pca"].transform(pca["scaler"].transform(f[pca["cols"]]))
            ev = pca["pca"].explained_variance_ratio_
            fig = go.Figure()
            for e in [e for e in ESTADO if e in estados]:
                m = (f.Target == e).values
                fig.add_trace(go.Scattergl(
                    x=Z[m, 0], y=Z[m, 1], mode="markers", name=ESTADO[e],
                    marker=dict(color=COLOR[e], size=6, opacity=0.55, line=dict(width=0.5, color=TARJETA)),
                    customdata=np.c_[f.loc[m, "age"], f.loc[m, "appr_1s"], f.loc[m, "grade_1s"]],
                    hovertemplate=ESTADO[e] + "<br>Edad: %{customdata[0]}<br>Aprobadas 1er sem.: %{customdata[1]}"
                                  "<br>Nota 1er sem.: %{customdata[2]:.1f}<extra></extra>"))
            estilo(fig, "Mapa de perfiles académicos", alto=420)
            fig.update_xaxes(title=f"Volumen de actividad académica ({ev[0]:.0%} de la variación)", zeroline=False, showticklabels=False)
            fig.update_yaxes(title=f"Calidad del rendimiento ({ev[1]:.0%})", zeroline=False, showticklabels=False, showgrid=False)
            st.plotly_chart(fig, width="stretch", config=CONFIG)
            st.caption("Cada punto es un estudiante; los puntos cercanos tienen perfiles parecidos (análisis de componentes principales).")

# ================================================================== 2. Riesgo de abandono
with tab2:
    st.markdown("<p class='seccion'>Estimar la probabilidad de que un estudiante abandone, con la información disponible "
                "al terminar el 1er semestre.</p>", unsafe_allow_html=True)
    feats = logit["features"]
    perfil = df[feats].mode().iloc[0].copy()                       # valores más frecuentes
    for c in df[feats].select_dtypes("number").columns:
        if df[c].nunique() > 10:
            perfil[c] = float(df[c].median())

    c1, c2 = st.columns(2, gap="large")
    with c1, tarjeta("stretch"):
        st.markdown("##### Al ingresar")
        cursos = sorted(df.Course.unique())
        perfil["Course"] = st.selectbox("Carrera", cursos, index=cursos.index(int(perfil["Course"])),
                                        format_func=lambda k: COURSES.get(k, str(k)))
        a, b, c = st.columns([0.9, 1.25, 1])
        perfil["age"] = a.number_input("Edad", 17, 70, int(perfil["age"]))
        perfil["gender"] = 1 if b.radio("Género", ["Mujer", "Varón"], horizontal=True) == "Varón" else 0
        perfil["scholarship"] = 1 if c.radio("¿Tiene beca?", ["No", "Sí"], horizontal=True) == "Sí" else 0
        perfil["admission_grade"] = st.slider("Nota de admisión (escala 0–200)", 95.0, 190.0, float(perfil["admission_grade"]), step=0.5)
    with c2, tarjeta("stretch"):
        st.markdown("##### En el 1er semestre")
        a, b, c = st.columns(3)
        perfil["enr_1s"] = a.number_input("Materias inscriptas", 0, 26, int(perfil["enr_1s"]))
        perfil["eval_1s"] = b.number_input("Evaluaciones rendidas", 0, 45, int(perfil["eval_1s"]))
        perfil["appr_1s"] = c.number_input("Materias aprobadas", 0, 26, int(perfil["appr_1s"]), key="aprobadas")
        if perfil["appr_1s"] == 0:
            perfil["grade_1s"] = 0.0
            st.slider("Nota promedio de las aprobadas (escala 0–20)", 0.0, 20.0, 0.0, disabled=True,
                      help="Sin materias aprobadas no hay nota promedio.")
        else:
            perfil["grade_1s"] = st.slider("Nota promedio de las aprobadas (escala 0–20)", 10.0, 20.0,
                                           max(10.0, float(perfil["grade_1s"])), step=0.1, help="En Portugal se aprueba con 10.")

    with st.expander("Más datos del estudiante"):
        a, b, c = st.columns(3)
        perfil["Marital status"] = a.selectbox("Estado civil", list(ESTADO_CIVIL), format_func=ESTADO_CIVIL.get)
        perfil["prev_grade"] = b.slider("Nota del secundario (0–200)", 95.0, 190.0, float(perfil["prev_grade"]), step=0.5)
        perfil["cred_1s"] = c.number_input("Materias convalidadas (1er sem.)", 0, 20, int(perfil["cred_1s"]))
        a, b, c = st.columns(3)
        perfil["displaced"] = int(a.checkbox("Se mudó para estudiar", value=bool(perfil["displaced"])))
        perfil["special_needs"] = int(b.checkbox("Necesidades educativas especiales", value=bool(perfil["special_needs"])))
        perfil["international"] = int(c.checkbox("Estudiante internacional", value=bool(perfil["international"])))
        st.caption("El resto de los datos (modo de ingreso, estudios previos, estudios de los padres, orden de preferencia y "
                   "contexto económico) se fija en el valor más frecuente entre los estudiantes.")
    perfil["Daytime/evening attendance"] = 0 if int(perfil["Course"]) in NOCTURNAS else 1   # el turno lo define la carrera

    # Validaciones de coherencia
    errores = []
    if perfil["appr_1s"] > perfil["enr_1s"] + perfil["cred_1s"]:
        errores.append("Las materias aprobadas no pueden superar a las inscriptas (más las convalidadas).")
    if perfil["eval_1s"] < perfil["appr_1s"] - perfil["cred_1s"]:
        errores.append("Para aprobar materias hay que rendir al menos esa cantidad de evaluaciones.")

    if errores:
        for e in errores:
            st.error(e)
    else:
        pipe = logit["modelo"]
        X1 = pd.DataFrame([perfil])[feats]
        p = pipe.predict_proba(X1)[0, 1]
        with tarjeta():
            r1, r2 = st.columns([1, 2.2], gap="large")
            with r1:
                nivel = "Alto" if p >= 0.5 else ("Medio" if p >= 0.2 else "Bajo")
                st.metric("Riesgo estimado de abandono", f"{p:.0%}", f"{(p - tasa_global) * 100:+.0f} pp vs. promedio",
                          delta_color="inverse")
                st.markdown(f"**Nivel: {nivel}**  \n<span style='color:{TEXTO_2};font-size:0.9rem'>Promedio de todos los estudiantes: "
                            f"{tasa_global:.0%}. Referencia: bajo < 20 %, alto ≥ 50 %.</span>", unsafe_allow_html=True)
            with r2:
                # Contribución de cada variable al log-odds, frente al estudiante promedio
                prep, coef = pipe.named_steps["p"], pipe.named_steps["m"].coef_[0]
                denso = lambda a: a.toarray() if hasattr(a, "toarray") else np.asarray(a)  # noqa: E731
                xc, xm = denso(prep.transform(X1))[0], denso(prep.transform(df[feats])).mean(axis=0)
                nombres = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
                orig = [next((c for c in CAT_COLS if n.startswith(c + "_")), n) for n in nombres]
                contrib = pd.Series((xc - xm) * coef, index=orig).groupby(level=0).sum()
                top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6)[::-1]
                fig = go.Figure(go.Bar(
                    x=top.values, y=[NOMBRE.get(i, i) for i in top.index], orientation="h",
                    marker=dict(color=[SUBE if v > 0 else BAJA for v in top.values], cornerradius=4),
                    hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
                estilo(fig, "Qué está pesando en esta predicción", alto=300)
                fig.add_vline(x=0, line_color=EJE, line_width=1)
                fig.update_xaxes(title="Naranja: sube el riesgo · Azul: lo baja (vs. el estudiante promedio)", showticklabels=False)
                fig.update_yaxes(showgrid=False)
                st.plotly_chart(fig, width="stretch", config=CONFIG)
            st.caption("Modelo: regresión logística (AUC 0,89 en datos no usados para entrenar; probabilidades bien calibradas).")

# ================================================================== 3. Efecto de la beca
with tab3:
    st.markdown("<p class='seccion'>¿Cuánto cambia la probabilidad de abandonar si se otorga una beca?</p>", unsafe_allow_html=True)
    ate = {r["Estimador"]: r for r in res["ate_tabla"]}
    aipw, cruda = ate["LinearDRLearner (AIPW)"], ate["Diferencia cruda (no ajustada)"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Efecto estimado de la beca", f"{aipw['ATE (pp)']:.1f} pp".replace(".", ","),
              help="Cambio promedio en la probabilidad de abandono, en puntos porcentuales (estimador AIPW).")
    m2.metric("Rango plausible (IC 95 %)", f"{aipw['IC95 inf']:.0f} a {aipw['IC95 sup']:.0f} pp")
    m3.metric("Diferencia sin ajustar", f"{cruda['ATE (pp)']:.1f} pp".replace(".", ","),
              help="Comparación directa entre becarios y no becarios, sin tener en cuenta en qué más se diferencian.")
    st.caption(f"Los becarios abandonan {abs(cruda['ATE (pp)']):.0f} puntos menos, pero parte de esa diferencia se debe a que ya eran "
               f"distintos al ingresar (por ejemplo, más jóvenes). Comparando estudiantes parecidos, el efecto atribuible a la beca "
               f"es de unos {abs(aipw['ATE (pp)']):.0f} puntos.")

    with tarjeta():
        st.markdown("##### Pruebas de robustez")
        explicacion = {"Placebo": "Con una beca asignada al azar, el efecto desaparece.",
                       "Causa común aleatoria": "Agregar una variable irrelevante no cambia el efecto.",
                       "Subconjunto (80%)": "Con el 80 % de los datos, el efecto se mantiene."}
        for col, r in zip(st.columns(3), res["refutaciones"]):
            caja = col.success if r["Aprobado"] else col.error
            caja(f"**{r['Refutador']}**: {'aprobada' if r['Aprobado'] else 'no aprobada'}  \n{explicacion.get(r['Refutador'], '')}")

    g1, g2 = st.columns(2)
    with g1, tarjeta("stretch"):
        st.markdown("##### Supuestos del análisis")
        con_u = st.toggle("Mostrar factores no medidos (U)", value=True)
        # Columna central: Z arriba, M y C entre T e Y, U abajo; así ninguna flecha atraviesa un nodo
        pos = {"Z": (1.3, 1.05), "M": (1.3, 0.42), "T": (0, 0), "Y": (2.6, 0), "C": (1.3, -0.42), "U": (1.3, -1.0)}
        info = {
            "Z": ("Perfil previo", "Edad, carrera, notas previas, familia.<br>Se ajusta por estas variables."),
            "U": ("No medido", "Ingresos del hogar, motivación, trabajo.<br>Si existe, puede sesgar el resultado."),
            "T": ("Beca", "El tratamiento cuyo efecto se estima."),
            "M": ("Rendimiento 1er sem.", "Camino por el que la beca podría actuar.<br>No se ajusta: bloquearía parte del efecto."),
            "C": ("Cuotas al día", "Consecuencia de la beca y del abandono.<br>No se ajusta: crearía un sesgo."),
            "Y": ("Abandono", "El resultado."),
        }
        aristas = [tuple(e) for e in res["dag_conceptual"] if con_u or "U" not in e]
        nodos = sorted({n for e in aristas for n in e}, key=list(pos).index)
        fig = go.Figure()
        for a, b in aristas:
            fig.add_annotation(x=pos[b][0], y=pos[b][1], ax=pos[a][0], ay=pos[a][1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1.4, standoff=24, startstandoff=24,
                               arrowcolor="#c9a3a3" if "U" in (a, b) else "#9a9a9a")
        colores = {"T": BAJA, "Y": SUBE, "U": "#ddd6c8"}
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodos], y=[pos[n][1] for n in nodos], mode="markers+text",
            marker=dict(size=44, color=[colores.get(n, "#f1ece1") for n in nodos], line=dict(width=1.5, color="#8a8a8a")),
            text=[f"<b>{n}</b>" for n in nodos], textfont=dict(color=["white" if n in ("T", "Y") else TEXTO for n in nodos], size=14),
            customdata=[[info[n][0], info[n][1]] for n in nodos],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>"))
        for n in nodos:   # T e Y: etiqueta abajo; nodos de la columna central: a la derecha
            abajo = n in ("T", "Y")
            fig.add_annotation(x=pos[n][0] + (0 if abajo else 0.17), y=pos[n][1] - (0.21 if abajo else 0), text=info[n][0],
                               showarrow=False, xanchor="center" if abajo else "left", font=dict(size=12, color=TEXTO_2),
                               bgcolor=TARJETA, borderpad=2)
        estilo(fig, alto=500)
        fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=8, b=8))
        fig.update_xaxes(visible=False, range=[-0.4, 3.0])
        fig.update_yaxes(visible=False, range=[-1.25, 1.3])
        st.plotly_chart(fig, width="stretch", config=CONFIG)
    with g2, tarjeta("stretch"):
        st.markdown("##### Efecto según el perfil")
        a, b = st.columns(2)
        notas = sorted(grilla.admission_grade.unique())
        nota = a.select_slider("Nota de admisión", notas, value=min(notas, key=lambda v: abs(v - 125)))
        genero = 1 if b.radio("Género ", ["Mujer", "Varón"], horizontal=True) == "Varón" else 0
        edad_sel = st.slider("Edad", int(grilla.age.min()), int(grilla.age.max()), 20)
        cur = grilla[(grilla.admission_grade == nota) & (grilla.gender == genero)].sort_values("age")
        fila = cur[cur.age == edad_sel].iloc[0]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[cur.age, cur.age[::-1]], y=np.r_[cur.ic_sup, cur.ic_inf[::-1]], fill="toself",
                                 fillcolor="rgba(37,125,224,0.13)", line=dict(width=0), hoverinfo="skip", name="IC 95 %"))
        fig.add_trace(go.Scatter(x=cur.age, y=cur.cate, mode="lines", line=dict(color=BAJA, width=2), name="Efecto estimado",
                                 hovertemplate="Edad %{x}: %{y:.1f} pp<extra></extra>"))
        fig.add_trace(go.Scatter(x=[edad_sel], y=[fila.cate], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(size=11, color=BAJA, line=dict(width=2, color=TARJETA))))
        fig.add_hline(y=0, line_color=EJE, line_width=1)
        estilo(fig, alto=330)
        fig.update_layout(margin=dict(l=8, r=8, t=30, b=8))
        fig.update_xaxes(title="Edad al ingreso")
        fig.update_yaxes(title="Cambio en la prob. de abandono (pp)")
        st.plotly_chart(fig, width="stretch", config=CONFIG)
        st.markdown(f"Para este perfil, la beca reduce la probabilidad de abandono en **{-fila.cate:.0f} puntos** "
                    f"(rango plausible: {-fila.ic_sup:.0f} a {-fila.ic_inf:.0f}).")
        if edad_sel > 25:
            st.warning("Hay pocos becarios mayores de 25 años: en esta zona la estimación es poco precisa.")

    with tarjeta():
        st.markdown("##### ¿Cuántos abandonos se evitarían?")
        a, b = st.columns([1, 2.2], gap="large")
        n_becas = a.number_input("Becas a otorgar a estudiantes con el perfil elegido", 10, 5000, 100, step=10)
        b.markdown(f"<div style='padding-top:1.9rem'>Se evitarían unos <b>{n_becas * -fila.cate / 100:.0f} abandonos</b> "
                   f"(entre {max(0, n_becas * -fila.ic_sup / 100):.0f} y {n_becas * -fila.ic_inf / 100:.0f}). "
                   f"<span style='color:{TEXTO_2}'>No incluye costos.</span></div>", unsafe_allow_html=True)

st.divider()
st.caption("TP Integrador · Estadística Aplicada y Modelos de Regresión · UCA 2026 · "
           "[Repositorio](https://github.com/gonzadeg/TP_Integrador_Final) · Datos: UCI Machine Learning Repository (id 697), CC BY 4.0")
