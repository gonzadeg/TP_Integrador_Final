# 🎓 TP Integrador: Decision Intelligence Capstone

**Estadística Aplicada y Modelos de Regresión (EAyMR 2026) · UCA, Facultad de Ingeniería y Ciencias Agrarias**
Prof. Titular: Ivan Gonzalo Vilaboa

**Web App desplegada:** [LINK_DEL_DEPLOY](LINK_DEL_DEPLOY) · 📓 **Notebook:** [`notebooks/TP_Integrador_Final.ipynb`](notebooks/TP_Integrador_Final.ipynb) · 📝 **Bitácora:** [`BITACORA.md`](BITACORA.md)

## Equipo y roles Scrum

| Rol | Integrante |
|---|---|
|  Project Lead & Scrum Master | *[completar]* |
|  Backend & Machine Learning / Causal Engineer | *[completar]* |
|  Frontend & UI/UX Engineer | *[completar]* |
|  QA & Validation Engineer | *[completar]* |

## El problema

Una universidad quiere **anticipar el abandono** de sus estudiantes y saber si **otorgar una beca lo reduce realmente**. Son dos preguntas distintas:

| | Pregunta | Herramienta |
|---|---|---|
| **Predictiva** $P(Y \mid X)$ | ¿Qué estudiantes tienen mayor riesgo de abandonar, al ingreso, tras el 1er semestre o tras el 2º? | Logit, Naive Bayes, CART, Random Forest |
| **Causal** $P(Y \mid do(T))$ | ¿Cuánto cambia la probabilidad de abandono si se otorga una beca? | DAG, DoWhy, IPW/AIPW, Double ML |

**Dataset:** [*Predict Students' Dropout and Academic Success*](https://archive.ics.uci.edu/dataset/697) (UCI, Realinho et al., 2021): 4.424 estudiantes del Instituto Politécnico de Portalegre, 36 variables. Se descarga automáticamente al correr el notebook.

## Arquitectura del proyecto

```mermaid
flowchart LR
    A[Fase 1<br/>EDA, contrastes, ANOVA] --> B[Fase 2<br/>Gauss-Markov, VIF, PCA]
    B --> C[Fase 3<br/>Torneo ML + calibración]
    C --> D[Fase 4<br/>DAG, DoWhy, DML/CATE,<br/>refutaciones]
    D --> E[artifacts/<br/>modelos y resultados]
    E --> F[Fase 5<br/>Web App en producción]
```

## Resultados principales

- **Abandono:** 32,1 %. Becarios 12,2 % vs no becarios 38,7 % (asociación, no causalidad).
- **Fase 2:** OLS con R² = 0,50, heterocedasticidad corregida con errores HC3, sin puntos con D de Cook > 0,5; PCA retiene 5 componentes (76 % de la varianza).
- **Fase 3 (predicción):** AUC en Test de **0,78** al ingreso, **0,89** tras el 1er semestre y 0,93 en el escenario retrospectivo (solo cota superior, por leakage temporal). Logit y Random Forest rinden igual; Logit es el modelo elegido por CV por simpleza y calibración.
- **Fase 4 (causal):** efecto de la beca de **−16 a −18 pp** sobre la probabilidad de abandono según el estimador (regresión, IPW, AIPW, DML), con las 3 refutaciones aprobadas. Es un resultado *condicional* a la ignorabilidad: la sensibilidad indica que un confusor no observado necesitaría un R² parcial > 15 % con la beca y con el abandono para anularlo.
- **Mensaje clave:** la variable más importante del Random Forest (`appr_1s`) **no es una palanca causal**.

Todo el detalle y las decisiones están en el notebook y en [`BITACORA.md`](BITACORA.md).

## Web App (Fase 5)

Aplicación interactiva con tres módulos:
1. **Diagnóstico y exploración:** filtros, inspección de variables y proyección de casos en las dos primeras componentes principales.
2. **Predictivo ("What-Is"):** ingresás los datos de un estudiante y devuelve la probabilidad calibrada de abandono y la importancia de variables para ese caso.
3. **Simulación causal ("What-If"):** DAG, ATE global, curva de CATE según el perfil y semáforo con las 3 refutaciones.

## Estructura del repositorio

```
├── README.md
├── BITACORA.md              # 5 entradas de ingeniería
├── requirements.txt         # dependencias fijadas
├── notebooks/
│   └── TP_Integrador_Final.ipynb
├── src/                     # funciones reutilizables
├── app/                     # Web App (Streamlit)
├── tests/                   # pytest: leakage, supuestos, dimensiones
└── artifacts/               # modelos .joblib y causal_results.json (los genera el notebook)
```

## Cómo reproducir

```bash
# 1. Clonar
git clone https://github.com/USUARIO/TP_Integrador_Final.git
cd TP_Integrador_Final

# 2. Entorno virtual e instalación
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Notebook: Kernel > Restart & Run All (descarga el dataset solo)
cd notebooks && jupyter lab TP_Integrador_Final.ipynb

# 4. Tests
cd .. && pytest tests/

# 5. Web App en local
streamlit run app/app.py
```

**Notas:** el notebook usa semilla fija (`SEED = 42`) y genera `data.csv` y `artifacts/` en su carpeta. Para una corrida más rápida se pueden reducir las simulaciones y árboles con las variables de entorno `TPI_SIMS` y `TPI_TREES`.

## Stack

pandas · NumPy · SciPy · statsmodels · scikit-learn · DoWhy · EconML · networkx · matplotlib · seaborn · Streamlit · pytest

## Referencias

- Realinho, V., Machado, J., Baptista, L., Martins, M. V. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.
- Chernozhukov et al. (2018). *Double/debiased machine learning for treatment and structural parameters*.
- Cinelli, C. y Hazlett, C. (2020). *Making sense of sensitivity: extending omitted variable bias*.
