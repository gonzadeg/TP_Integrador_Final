# Bitácora de ingeniería

Registro de decisiones del equipo. Cada entrada la firma el responsable del rol correspondiente.

> Plantilla: reemplazar las guías entre corchetes por el texto del equipo, con sus propias palabras.

---

## Entrada 1: Marco estratégico e hipótesis

**Responsable:** [nombre, Project Lead & Scrum Master] · **Fecha:** [fecha]

- Preguntas del trabajo (predictiva y causal) y por qué importan para una institución educativa.
- Por qué se eligió el dataset UCI 697: tamaño (4.424 estudiantes, 36 variables), variable de resultado clara, presencia de un tratamiento evaluable (la beca).
- Mapa conceptual: qué decisión real podría apoyar el trabajo (alerta temprana de abandono, asignación de becas).
- Hipótesis iniciales del equipo [completar: qué esperaban encontrar antes de analizar los datos].

## Entrada 2: Matriz de decisiones estadísticas y supuestos

**Responsable:** [nombre, Backend & ML / Causal Engineer] · **Fecha:** [fecha]

| Análisis | Supuesto | Cómo se testeó | Resultado | Decisión y por qué |
|---|---|---|---|---|
| Faltantes | MCAR / MAR | Logit de "nota = 0" sobre covariables basales | Se descarta MCAR | No imputar: nota 0 = ninguna materia aprobada |
| ANOVA | Normalidad, homocedasticidad | Asimetría, curtosis, Q-Q, Levene | Levene no rechaza | ANOVA clásico + Welch y Kruskal-Wallis como control; Tukey |
| OLS | Homocedasticidad | Breusch-Pagan | Rechaza | Errores estándar robustos HC3 |
| OLS | Multicolinealidad | VIF iterativo | VIF > 10 en `enr_1s` | Eliminación iterativa hasta VIF < 5 |
| [completar] | | | | |

## Entrada 3: Autopsia de experimentos fallidos

**Responsable:** [nombre] · **Fecha:** [fecha]

Para cada experimento: qué se intentó, qué salió mal, cómo se detectó, qué se aprendió y cómo se corrigió.

1. **Colinealidad exacta en el ajuste causal.** [Contar con sus palabras: "Daytime/evening attendance" era exactamente 1 − (carrera 8014 + carrera 9991), lo que hacía singular la matriz de diseño y generaba advertencias. Se detectó por los `SingularMatrixWarning`; se eliminó la variable y se agregó un `assert` de rango completo.]
2. **Árbol de decisión sin podar.** [AUC 1,00 en Train y 0,73 en Test: memorizaba los datos. Se corrigió con poda por complejidad, eligiendo α por validación cruzada.]
3. **Notebook ejecutado fuera de orden.** [Los outputs guardados no correspondían a una ejecución de arriba a abajo (DoWhy modificaba el DataFrame en el lugar). Se corrigió pasando copias y verificando con *Restart & Run All*.]
4. [Opcional: variables del 2º semestre tratadas como mediadores, luego excluidas por posible causalidad inversa.]

## Entrada 4: Formalización del debate causal

**Responsable:** [nombre, Backend & ML / Causal Engineer] · **Fecha:** [fecha]

- Justificación de cada arista del DAG (Z → T, Z → Y, T → M → Y, T → C ← Y) como hipótesis de dominio.
- Por qué no se ajusta por M (rendimiento del 1er semestre) ni por C (cuotas al día).
- Confusores no observados plausibles (ingresos del hogar, motivación, situación laboral) y qué tan fuertes deberían ser para anular el efecto (robustness value 0,15).
- Amenazas a la validez interna: temporalidad no documentada de la beca, censura de los estudiantes "Enrolled", solapamiento pobre en mayores de 25 años.

## Entrada 5: Trazabilidad y uso ético de asistentes de IA

**Responsable:** [nombre, QA & Validation Engineer] · **Fecha:** [fecha]

**Herramientas usadas y para qué:** [completar: qué IA, en qué etapa, qué se le pidió; incluir ejemplos de prompts reales].

**Errores o alucinaciones detectados** [revisar y redactar con sus palabras]:

| Qué afirmó o hizo la IA | Por qué estaba mal | Cómo se detectó |
|---|---|---|
| Interpretó el robustness value como el mínimo que un confusor debe explicar en ambas variables | El RV corresponde al caso de igual fuerza; un confusor asimétrico también puede anular el efecto | Revisión cruzada con otra herramienta y la bibliografía (Cinelli y Hazlett, 2020) |
| Presentó LinearDML con efecto constante como estimador del ATE | Con heterogeneidad estima un promedio ponderado por e(1−e) | Ídem; se agregó un estimador AIPW |
| Recomendó focalizar becas por nota de admisión | El contraste formal de heterogeneidad no era significativo (p = 0,76) | Ídem |
| Trató variables del 2º semestre como mediadores | Pueden ser consecuencia del abandono | Ídem |
| [completar con lo que haya encontrado el equipo] | | |

**Pruebas determinísticas para verificar los resultados:**

- DoWhy (regresión) reproduce el coeficiente de una regresión OLS hecha a mano (−16,84 pp).
- El IPW de DoWhy, con el mismo modelo de propensión, coincide con la implementación propia (−16,04 pp).
- El criterio backdoor se verifica con d-separación sobre el DAG, y DoWhy identifica el mismo conjunto de ajuste.
- Tests de `pytest` en `/tests`: integridad de datos, ausencia de fuga de información y reproducción de las métricas del notebook.
