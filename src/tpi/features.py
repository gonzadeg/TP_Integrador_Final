"""Variables de cada escenario predictivo (idénticas a la sección 3.0 del notebook)."""

SEED = 42

CAT_COLS = ["Course", "Marital status", "Application mode", "Previous qualification",
            "Mother's qualification", "Father's qualification"]
BASE_NUM = ["admission_grade", "prev_grade", "age", "gender", "displaced", "special_needs", "international", "scholarship",
            "unemployment", "inflation", "gdp", "Application order", "Daytime/evening attendance"]
S1 = [f"{v}_1s" for v in ["cred", "enr", "eval", "appr", "grade", "noeval"]]
S2 = [f"{v}_2s" for v in ["cred", "enr", "eval", "appr", "grade", "noeval"]]

SCENARIOS = {
    "A": BASE_NUM,                                   # al ingreso
    "B": BASE_NUM + S1,                              # tras el 1er semestre (modelo principal)
    "C": BASE_NUM + S1 + S2 + ["fees_ok", "debtor"],  # retrospectivo, no operativo
}

# Variables que NO pueden usarse en un modelo prospectivo del escenario B (posteriores al 1er semestre)
POST_B = S2 + ["fees_ok", "debtor", "Target", "dropout"]

# Códigos de carrera según la documentación de UCI
COURSES = {33: "Tecnologías de producción de biocombustibles", 171: "Diseño de animación y multimedia",
           8014: "Servicio social (nocturno)", 9003: "Agronomía", 9070: "Diseño de comunicación", 9085: "Enfermería veterinaria",
           9119: "Ingeniería informática", 9130: "Equinocultura", 9147: "Gestión", 9238: "Servicio social", 9254: "Turismo",
           9500: "Enfermería", 9556: "Higiene oral", 9670: "Publicidad y marketing", 9773: "Periodismo y comunicación",
           9853: "Educación básica", 9991: "Gestión (nocturno)"}
