# Bitácora de ingeniería

Registro de decisiones del equipo. Cada entrada la firma el responsable del rol correspondiente.

---

## Entrada 1: Marco estratégico e hipótesis

**Responsable:** Mateo Moreno, Project Lead & Scrum Master · **Fecha:** 08/12/2026

**Preguntas del trabajo.**
1. *Predictiva:* ¿qué estudiantes tienen mayor riesgo de abandonar la carrera, con la información disponible en cada momento (al ingreso y tras el 1er semestre)?
2. *Causal:* ¿cuál es el efecto de otorgar una beca sobre la probabilidad de abandono?

Las dos preguntas apoyan decisiones distintas de una institución: la primera sirve para un sistema de alerta temprana (a quién ofrecer tutorías o seguimiento); la segunda, para decidir si ampliar o redirigir el programa de becas.

**Por qué este dataset.** *Predict Students' Dropout and Academic Success* (UCI 697) tiene 4.424 estudiantes y 36 variables sin valores faltantes, una variable de resultado clara (abandono al final de la duración normal de la carrera), información en distintos momentos de la trayectoria (ingreso, 1er y 2º semestre) y un tratamiento evaluable: la beca.

**Hipótesis de trabajo.**
- Los estudiantes que abandonan ingresan con menor nota de admisión que los que se gradúan.
- Los becarios abandonan menos, pero parte de esa diferencia se explica porque son distintos de entrada (por ejemplo, más jóvenes); el efecto causal debería ser menor que la diferencia cruda.
- El rendimiento del 1er semestre es el principal predictor del abandono, de modo que esperar al cierre del semestre mejora mucho la predicción respecto del momento del ingreso.

## Entrada 2: Matriz de decisiones estadísticas y supuestos

**Responsable:** Gonzalo Degiuseppe, Backend & ML / Causal Engineer · **Fecha:** 08/12/2026

| Análisis | Supuesto | Cómo se testeó | Resultado | Decisión y por qué |
|---|---|---|---|---|
| Faltantes | MCAR / MAR | Logit de "nota = 0" sobre covariables basales | Se descarta MCAR | No imputar: nota 0 = ninguna materia aprobada |
| Test de nota de admisión | Normalidad | Tamaño muestral y comparación con Mann-Whitney | Ambos tests coinciden | Welch (no asume varianzas iguales) con Mann-Whitney como control |
| ANOVA | Normalidad, homocedasticidad | Asimetría, curtosis, Q-Q, Levene | Levene no rechaza | ANOVA clásico, Welch y Kruskal-Wallis como control; post-hoc de Tukey |
| OLS | Homocedasticidad | Breusch-Pagan | Rechaza | Errores estándar robustos HC3 |
| OLS | Normalidad de residuos | Jarque-Bera, Q-Q | Rechaza | Inferencia apoyada en HC3 y en el tamaño muestral |
| OLS | Multicolinealidad | VIF iterativo | VIF > 10 en `enr_1s` | Eliminación iterativa hasta VIF < 5 |
| OLS | Observaciones influyentes | Distancia de Cook, leverage | Ninguna D > 0,5 | Se mantienen; Huber como chequeo de robustez |
| Ajuste causal | Rango completo de la matriz de confusores | Rango de [1, Z] | Colinealidad exacta (ver Entrada 3) | Se elimina la variable redundante y se agrega un `assert` |
| IPW | Positividad | Distribución del propensity score, ESS | 14 % fuera de [0,05; 0,95] | Se reporta el ESS y una sensibilidad recortando a [0,1; 0,9] |

## Entrada 3: Autopsia de experimentos fallidos

**Responsable:** Mateo Moreno, Project Lead & Scrum Master · **Fecha:** 08/12/2026

1. **Colinealidad exacta en el ajuste causal.** *Qué se intentó:* incluir "Daytime/evening attendance" entre los confusores. *Qué salió mal:* la variable es exactamente 1 − (carrera 8014 + carrera 9991), porque esas son las únicas carreras nocturnas; la matriz de diseño quedaba singular y la regresión tiraba decenas de `SingularMatrixWarning`. *Corrección:* se eliminó la variable y se agregó un `assert` que verifica que la matriz de confusores tenga rango completo. El efecto estimado no cambió (−16,84 pp), porque la información ya estaba en las dummies de carrera.
2. **Árbol de decisión sin podar.** *Qué se intentó:* un árbol sin restricciones. *Qué salió mal:* llegó a 32 niveles y 566 hojas, con AUC 1,00 en Train y 0,73 en Test: memorizaba los datos de entrenamiento. *Corrección:* poda por complejidad, eligiendo α con validación cruzada; el árbol podado (4 niveles, 9 hojas) tiene AUC 0,84 en Train y 0,85 en Test.
3. **Notebook ejecutado fuera de orden.** *Qué salió mal:* los resultados guardados no correspondían a una ejecución de arriba a abajo. DoWhy agregaba columnas al DataFrame original, y al volver a correr una celda se reutilizaba un propensity score viejo. *Corrección:* se pasan copias del DataFrame a DoWhy y el notebook se verifica con *Restart & Run All*.
4. **Variables del 2º semestre como mediadores.** *Qué se intentó:* tratar el rendimiento del 2º semestre como mediador en el DAG. *Qué salió mal:* esas variables pueden ser consecuencia del abandono (quien abandona no rinde), así que el DAG quedaba incoherente en el tiempo. *Corrección:* el mediador quedó solo con el rendimiento del 1er semestre y las variables del 2º se excluyeron del análisis causal.

## Entrada 4: Formalización del debate causal

**Responsable:** Gonzalo Degiuseppe, Backend & ML / Causal Engineer · **Fecha:** 08/12/2026

**Aristas del DAG (hipótesis de dominio, no mecanismos demostrados).**
- *Z → T:* la asignación de becas probablemente depende de características previas (edad, situación familiar, carrera, modo de ingreso).
- *Z → Y:* esas mismas características pueden afectar la permanencia.
- *T → M → Y:* la beca podría liberar tiempo de trabajo y mejorar el rendimiento del 1er semestre, y el rendimiento afectaría la permanencia (desánimo, pérdida de regularidad o de la beca). La importancia predictiva del rendimiento no prueba esta dirección.
- *T → C ← Y:* tener beca reduciría el riesgo de atrasarse con las cuotas, y quien abandona deja de pagar. Si "cuotas al día" fuera en cambio un indicador previo de la situación económica, sería un confusor; la documentación no permite decidirlo.

**Por qué no se ajusta por M ni por C.** Ajustar por el mediador bloquea la parte del efecto que pasa por el rendimiento (el efecto estimado baja a −11,3 pp); ajustar por un collider abre un camino espurio entre beca y abandono (−13,8 pp). El conjunto de ajuste válido es Z, verificado con d-separación y confirmado por DoWhy.

**Confusores no observados.** Los más plausibles son los ingresos del hogar, la motivación y la situación laboral. El robustness value es 0,15: un confusor con R² parcial menor al 15 % con la beca y con el abandono no alcanzaría para anular el efecto. Ningún grupo de covariables medido llega a ese nivel (el máximo es 4,3 %), pero un confusor asimétrico o mucho más fuerte, como el ingreso familiar si la beca se asigna por necesidad, podría hacerlo.

**Amenazas a la validez interna.** La fecha de otorgamiento de la beca no está documentada; los estudiantes "Enrolled" están censurados (sin ellos el efecto es −22,2 pp, otro estimando); hay poco solapamiento entre becarios y no becarios mayores de 25 años; y los datos son de una sola institución, así que la validez externa es desconocida.

## Entrada 5: Trazabilidad y uso ético de asistentes de IA

**Responsable:** Gonzalo Degiuseppe, QA & Validation Engineer · **Fecha:** 08/12/2026

**Herramientas usadas y para qué.**
- **Claude (Anthropic).** Se usó para:
  1. Revisar el notebook contra la consigna, ejecutarlo de punta a punta y verificar que el texto coincidiera con los resultados.
  2. Corregir código y texto del notebook: odds ratios con IC, F1 macro y ponderado, búsqueda completa de hiperparámetros del Random Forest, calibración, curvas de CATE, DAG pasado a DoWhy, eliminación de la variable colineal, estimador AIPW y reescritura de las interpretaciones con los números reales.
  3. Generar la estructura del repositorio: README, `requirements.txt`, código en `src/`, tests de `pytest`, el workflow de GitHub Actions, la primera versión de la Web App y la plantilla de esta bitácora.
  4. Guiar la configuración de GitHub (protección de la rama `main` y flujo de Pull Requests).
  5. Publicar la Web App en Streamlit Community Cloud y rediseñarla (gráficos interactivos, validaciones de los datos de entrada, tarjetas y paleta apta para daltonismo). Los textos finales y el estilo visual los definió el equipo, y Claude los implementó.
- **Una segunda IA**, usada como auditoría independiente de la versión corregida por Claude. Detectó 8 problemas metodológicos, que se incorporaron.

Ejemplos de prompts usados: *"Tengo que hacer el TP de la consigna. Ya lo hice. Quiero que me lo corrijas y me digas si falta algo o hay algo mal implementado"*; *"Una IA me dijo todo esto, ¿qué opinás?"*, seguido de *"Aplicalas"*.

**Errores o alucinaciones detectados.**

| Qué afirmó o hizo la IA | Por qué estaba mal | Cómo se detectó |
|---|---|---|
| Claude afirmó que el notebook original no tenía resultados guardados | Los tenía; solo faltaban los números de ejecución de las celdas (típico de Colab) | Inspección directa del archivo; Claude lo corrigió en la misma sesión |
| Claude interpretó el robustness value como el mínimo que un confusor debe explicar en ambas variables | El RV corresponde al caso de igual fuerza; un confusor asimétrico también puede anular el efecto | Auditoría con la segunda IA y la bibliografía (Cinelli y Hazlett, 2020) |
| Claude presentó LinearDML con efecto constante como estimador del ATE | Con heterogeneidad estima un promedio ponderado por e(1−e) | Ídem; se agregó un estimador AIPW |
| Claude recomendó focalizar becas por nota de admisión | El contraste formal de heterogeneidad no era significativo (p = 0,76) | Ídem; se retiró la recomendación |
| Claude trató variables del 2º semestre como mediadores | Pueden ser consecuencia del abandono | Ídem; se excluyeron del análisis causal |
| Claude eligió el modelo y la calibración mirando los resultados en Test | La selección debe hacerse con validación cruzada en Train | Ídem; se rehízo la selección con CV |

**Pruebas determinísticas para verificar los resultados.**
- DoWhy (regresión) reproduce el coeficiente de una regresión OLS hecha a mano (−16,84 pp).
- El IPW de DoWhy, con el mismo modelo de propensión, coincide con la implementación propia (−16,04 pp).
- El criterio backdoor se verifica con d-separación sobre el DAG, y DoWhy identifica el mismo conjunto de ajuste.
- El notebook se re-ejecutó con las versiones fijadas en `requirements.txt` y reproduce exactamente los mismos números.
- Tests de `pytest` en `/tests`: integridad de datos, ausencia de fuga de información y reproducción de las métricas del notebook.

**Criterio del equipo.** Salvo la estructura inicial del repositorio, que se subió directamente a `main`, los cambios se integran mediante Pull Requests revisados por otro integrante.
