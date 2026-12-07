# Abandono universitario y becas: predicción e inferencia causal

[![Quality Gate](https://github.com/gonzadeg/TP_Integrador_Final/actions/workflows/ci.yml/badge.svg)](https://github.com/gonzadeg/TP_Integrador_Final/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)
![Datos](https://img.shields.io/badge/datos-UCI%20697-lightgrey)

TP Integrador de Estadística Aplicada y Modelos de Regresión (EAyMR 2026, UCA).

**Web App:** [completar con el link de Streamlit Cloud]

## Preguntas

1. **Predictiva:** ¿qué estudiantes tienen mayor riesgo de abandonar la carrera, con la información disponible en cada momento (al ingreso, tras el 1er semestre)?
2. **Causal:** ¿cuál es el efecto de otorgar una beca sobre la probabilidad de abandono?

## Resultados principales

- La regresión logística con la información del 1er semestre es el modelo elegido (AUC 0,89 en Test, bien calibrado). Con información disponible al ingreso el AUC baja a 0,78.
- Los becarios abandonan 26,5 puntos porcentuales menos que los no becarios. Ajustando por 55 covariables previas, el efecto estimado de la beca es de entre −16 y −18 pp (AIPW: −18,4 pp, IC 95 % −21,2 a −15,6). Las tres refutaciones de DoWhy se aprueban.
- El resultado causal depende de supuestos que no se pueden verificar del todo (en particular, que no haya confusores sin medir, como los ingresos del hogar). Ver sección 4.8 del notebook.

## Equipo y roles

| Rol | Integrante | GitHub |
|---|---|---|
| Project Lead & Scrum Master | Mateo Moreno | mateqado |
| Backend & ML / Causal Engineer | Gonzalo Degiuseppe | gonzadeg |
| Frontend & UI/UX Engineer | Mateo Moreno | mateqado |
| QA & Validation Engineer | Gonzalo Degiuseppe | gonzadeg |

## Flujo del proyecto

```mermaid
flowchart LR
    A[UCI 697<br/>data/data.csv] --> B[Notebook<br/>Fases 1 a 4]
    B --> C[artifacts/<br/>modelos, PCA,<br/>resultados causales]
    C --> D[Web App<br/>Streamlit]
    C --> E[tests/<br/>pytest]
    E --> F[Quality Gate<br/>GitHub Actions]
```

## Estructura del repositorio

```
├── app/
│   ├── streamlit_app.py      # Web App: exploración, predicción y simulación causal
│   └── requirements.txt      # dependencias mínimas de la app
├── artifacts/                # salidas del notebook que usa la app (modelos, PCA, JSON causal, grilla de CATE)
├── data/
│   └── data.csv              # dataset UCI 697 (se descarga automáticamente si falta)
├── notebooks/
│   └── TP_Integrador_Final.ipynb
├── src/tpi/                  # código reutilizable: carga de datos y definición de variables
├── tests/                    # tests de datos, fuga de información y artefactos
├── BITACORA.md               # bitácora de ingeniería (5 entradas)
└── requirements.txt          # entorno completo y fijado
```

## Cómo reproducirlo

Requiere Python 3.13.

```bash
git clone https://github.com/gonzadeg/TP_Integrador_Final.git
cd TP_Integrador_Final
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. **Notebook:** abrir `notebooks/TP_Integrador_Final.ipynb` y ejecutar *Restart & Run All* (unos 10 minutos). Regenera la carpeta `artifacts/`.
2. **Tests:** `pytest -v`
3. **Linter:** `ruff check src app tests`
4. **App local:** `streamlit run app/streamlit_app.py`

## Forma de trabajo

- Nadie sube cambios directo a `main`: cada tarea se hace en una rama propia y se integra con un Pull Request.
- Cada Pull Request corre automáticamente el linter y los tests (GitHub Actions).
- El QA revisa el Pull Request y deja su veredicto **[APROBADO]** o **[BLOQUEADO]**. Sin aprobación no se integra.

## Datos

Realinho, V., Vieira Martins, M., Machado, J. y Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Licencia CC BY 4.0.

## Uso de asistentes de IA

El equipo usó asistentes de IA durante el trabajo. Qué se les pidió, qué errores se detectaron y cómo se verificaron está documentado en la Entrada 5 de [BITACORA.md](BITACORA.md).
