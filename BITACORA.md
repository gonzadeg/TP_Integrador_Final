# BITÁCORA DE INGENIERÍA — TPI Decision Intelligence Capstone

**EAyMR 2026 · UCA** · Dataset: *Predict Students' Dropout and Academic Success* (UCI, id 697)

> Cuaderno de laboratorio y registro de decisiones del equipo. **No** es un resumen del notebook ni un historial de commits: acá se explica *por qué* se decidió cada cosa. Las referencias `§x.y` apuntan a secciones de `TP_Integrador_Final.ipynb`.

| Rol Scrum | Integrante | Entradas de las que es responsable |
|---|---|---|
| Project Lead & Scrum Master | *[completar]* | 1 |
| Backend & ML / Causal Engineer | *[completar]* | 2, 4 |
| Frontend & UI/UX Engineer | *[completar]* | (apoya 1) |
| QA & Validation Engineer | *[completar]* | 3, 5 |

*(La asignación de responsables por entrada es una propuesta: ajustenla a cómo trabajaron realmente.)*

---

## Entrada 1 — Marco estratégico e hipótesis

**Responsable:** Project Lead & Scrum Master · **Firma:** *[completar]*

### 1.1 Preguntas fundacionales

| Tipo | Pregunta | Qué cambia si la respuesta es otra |
|---|---|---|
| Predictiva, $P(Y \mid X)$ | ¿Qué estudiantes tienen mayor riesgo de abandonar con la información disponible **al ingreso**, **tras el 1er semestre** y **tras el 2º**? | A quién se contacta / se ofrece tutoría |
| Causal, $P(Y \mid do(T))$ | ¿Cuánto cambia la probabilidad de abandono si se **otorga una beca**? | Dónde conviene invertir el presupuesto de becas |

Las dos preguntas se responden con herramientas distintas y **no son intercambiables**: el modelo predictivo sirve para *detectar* riesgo; solo el análisis causal (bajo supuestos explícitos) sirve para *decidir una intervención*.

### 1.2 Mapa conceptual de negocio

| Decisión de la universidad | Pregunta técnica | Herramienta | Fase |
|---|---|---|---|
| ¿Qué perfiles se asocian al abandono? | Contrastes, ANOVA, EDA | Welch, Kruskal-Wallis, Tukey | 1 |
| ¿Qué tan confiable es el modelo lineal de rendimiento? | Gauss-Markov, influyentes, VIF, PCA | OLS + HC3, Cook, VIF, PCA | 2 |
| ¿A quién alertar y cuándo? | Riesgo por momento (A: ingreso, B: tras 1er sem., C: retrospectivo) | Logit, Naive Bayes, CART, RF | 3 |
| ¿La beca reduce el abandono? ¿Para quién? | ATE / CATE | DoWhy, IPW, AIPW, DML | 4 |
| ¿Cuánto confiar en ese efecto? | Refutación y sensibilidad | 3 refutadores, robustness value | 4.5–4.6 |

### 1.3 Selección fundamentada del dataset

- **Fuente:** Realinho, Machado, Baptista y Martins (2021), registros del Instituto Politécnico de Portalegre (Portugal), ingresos entre 2008/09 y 2018/19 (§0).
- **Cumple el enunciado:** N = 4.424 (≥ 1.500), 36 variables explicativas (continuas, discretas y categóricas) y no es un *toy dataset* de la lista prohibida.
- **Por qué sirve para el problema:** tiene un tratamiento binario natural (`Scholarship holder`, 1.099 becarios vs 3.325 no becarios), un resultado binario (`dropout`) y abundantes covariables basales para ajuste causal.
- **Fricción real que encontramos:**
  - *Ceros estructurales:* 16,2 % (1er sem.) y 19,7 % (2º sem.) de los alumnos tienen nota 0; la nota es el promedio de materias aprobadas, así que `nota == 0` coincide exactamente con `aprobadas == 0` (§1.1). El 0 significa "nota no definida", no un faltante.
  - *Multicolinealidad estructural:* `enr_1s` con VIF = 11,1 (§2.4).
  - *Heterocedasticidad* en el modelo lineal (Breusch-Pagan, §2.2).
  - *Confusión:* los becarios son más jóvenes; diferencia cruda de −26,5 pp vs −16 a −18 pp ajustada (§4.8).
  - *Positividad débil:* 14 % de los casos con propensión fuera de [0,05; 0,95] (§4.3).
  - *Confusor no observado:* el dataset no mide ingresos del hogar ni motivación.
- **Limitaciones declaradas:** el dataset no tiene `NaN` ni duplicados (limpio en ese aspecto), es muy usado en la literatura, y **no registra la fecha del abandono**; además `Enrolled` está censurado (no sabemos si abandonarán).

### 1.4 Hipótesis de trabajo (formuladas antes de modelar)

| # | Hipótesis | Veredicto (ver notebook) |
|---|---|---|
| H1 | Quienes abandonan ingresan con menor nota de admisión | Se confirma, efecto **chico** (−3,8 puntos; d = −0,26) §1.2 |
| H2 | Los becarios abandonan menos | Se confirma como asociación (12,2 % vs 38,7 %) §1.2 |
| H3 | La nota del 1er semestre difiere entre Dropout / Enrolled / Graduate | Parcial: Graduate difiere de los otros dos; Dropout y Enrolled **no** difieren entre sí §1.3 |
| H4 | La beca reduce *causalmente* el abandono, en menor magnitud que la diferencia cruda | Compatible con los datos bajo los supuestos de identificación (−16 a −18 pp) §4.8 |
| H5 | Las variables más predictivas (rendimiento) no son palancas causales | Se sostiene como argumento estructural §4.8 |

---

## Entrada 2 — Matriz de decisiones estadísticas y supuestos

**Responsable:** Backend & ML / Causal Engineer · **Firma:** *[completar]*

| # | Supuesto / decisión | Evidencia | Violación y remediación | Justificación teórica |
|---|---|---|---|---|
| 1 | **Faltantes** (nota 0) | 16,2 % / 19,7 % de ceros; `nota==0 ⇔ aprobadas==0` (718/718 y 870/870) §1.1 | **No se imputa.** El ANOVA y el OLS usan solo alumnos con nota > 0; en Fase 3 los ceros se conservan | No es un dato perdido sino "nota no definida"; imputar con la media inventaría notas. El abandono es 79 % vs 23 % según haya o no nota, es decir, la ausencia es informativa |
| 2 | Test 1: diferencia de notas de admisión | n = 1.421 vs 2.209 | **Welch** (no t clásico) + Mann-Whitney como robustez | Welch no supone varianzas iguales y con tamaños distintos el t clásico puede sesgar la tasa de error; MW contrasta dominancia estocástica, no medias |
| 3 | Test 2: abandono becarios vs no becarios | 12,2 % vs 38,7 %, IC95 % de la diferencia (−29,0; −23,9) | z de dos proporciones; tamaño de efecto Cohen's h = −0,63 | Variable binaria: comparación de proporciones; se reporta tamaño de efecto además del p-valor |
| 4 | **Normalidad** (ANOVA, N = 3.706) | Shapiro sobre residuos p ≈ 1e-18, pero asimetría 0,48 y curtosis exc. 0,46 | **No se usa Shapiro para decidir.** Se decide por asimetría, curtosis y Q-Q | Con N grande Shapiro rechaza ante desvíos irrelevantes; el TCL protege la inferencia sobre medias |
| 5 | **Homocedasticidad** (ANOVA) | Levene p = 0,29 (no rechaza) | ANOVA clásico F = 249,7 como referencia, **Welch F = 246,4 como resultado principal**, Kruskal-Wallis H = 474,5 como chequeo | Levene no rechazando no prueba igualdad de varianzas; Welch es seguro en ambos casos. Se prefiere Welch a Kruskal-Wallis porque contrasta **medias** (lo que interesa); KW contrasta dominancia estocástica |
| 6 | **Post-hoc** | Tukey: Dropout–Enrolled p = 0,26; Graduate difiere de ambos | Tukey + Bonferroni (sensibilidad) | Control de la tasa de error por familia; con varianzas homogéneas Tukey es adecuado |
| 7 | **Homocedasticidad del OLS** | Breusch-Pagan p ≈ 1,8e-32 | **Errores estándar HC3** §2.5 | La heterocedasticidad no sesga los coeficientes pero invalida los EE clásicos y la eficiencia |
| 8 | **Normalidad de residuos del OLS** | Jarque-Bera rechaza; asimetría 0,29, curtosis 3,9 | Se mantiene MCO | BLUE no requiere normalidad; con N = 3.512 la inferencia asintótica es razonable |
| 9 | **Independencia** | Durbin-Watson = 2,02 | Solo informativo | Las filas son alumnos sin orden temporal: el estadístico no es interpretable |
| 10 | **Dependencia por carrera** | EE agrupados (17 carreras): `age`, `debtor` y `unemployment` dejan de ser significativas; con HC3 solo cambia `inflation` (p 0,058 → 0,0498, en el límite) | Se reporta como sensibilidad | Alumnos de una misma carrera comparten contexto; con 17 grupos el estimador agrupado es poco preciso, por eso se interpreta como chequeo |
| 11 | **Puntos influyentes** | 29 con \|r\|>3; 201 con D > 4/n; **ninguno** con D > 0,5 | Se inspeccionan las 10 más influyentes, se compara con Huber y se re-estima sin ellas (`grade_1s`: 0,572 → 0,606 Huber / 0,587 sin top-10); **se conservan** | Influencia ≠ error de medición; no se descarta sin evidencia objetiva de error |
| 12 | **Multicolinealidad** | VIF `enr_1s` = 11,1; `appr_1s` = 5,9; `cred_1s` = 5,5 | Se elimina `enr_1s` → VIF máx. 4,07; R² 0,504 → 0,503 | Redundante con aprobadas/reconocidas. La depuración se aplica **solo al modelo descriptivo**: en la especificación causal eliminar por VIF podría quitar confusores |
| 13 | **PCA sin leakage** | Kaiser: 5 componentes (76,1 %); 2 PC: 51,2 % | Escalador y PCA ajustados **solo en Train**; Test se transforma | Evita fuga de información de Test a la rotación |
| 14 | **Partición y validación** | Split 80/20 estratificado, semilla fija; CV estratificada 5 folds | Preprocesamiento dentro del `Pipeline` | Evita fuga entre folds; Test se usa **una sola vez** (§3.2) |
| 15 | **Leakage temporal en la predicción** | Variables del 2º semestre pueden ser consecuencia del abandono | **Tres escenarios** A (ingreso), B (tras 1er sem., modelo principal), C (retrospectivo, solo cota superior) §3.0 | Quien abandona deja de rendir: usar esas variables infla el desempeño sin ser operativo |
| 16 | **Selección del modelo** | CV en Train: Logit AUC 0,880 / Brier 0,121 vs RF 0,871 / 0,126 | Se elige **Logit** *antes* de mirar Test | Mismo desempeño que RF en Test (AUC 0,891; IC95 % de la diferencia pareada −0,012 a 0,012), más simple e interpretable (Odds Ratios) |
| 17 | **Calibración** | NB: Brier Test 0,174 → 0,150 con isotónica; RF: sin cambios | Se recalibra solo NB; no se adopta para RF | Una calibración monótona mejora las probabilidades sin alterar el ranking |
| 18 | **Estimando causal** | Regresión (LPM) y LinearDML con `X=None` estiman un promedio ponderado por $e(1-e)$, no el ATE | Se agrega **AIPW** y CausalForestDML, que apuntan al ATE §4.4 | Con efecto heterogéneo el coeficiente único no coincide con el ATE poblacional |

---

## Entrada 3 — Autopsia de experimentos fallidos (Data Autopsy)

**Responsable:** QA & Validation Engineer · **Firma:** *[completar]*

### Experimento fallido 1 — Árbol CART sin restricciones (sobreajuste severo)
- **Qué se probó:** `DecisionTreeClassifier` sin límites.
- **Qué falló:** creció hasta 32 niveles y 566 hojas; AUC **1,00 en Train vs 0,73 en Test** (accuracy 1,00 vs 0,75). Memorizó Train §3.3.
- **Qué se aprendió:** el AUC de Train no dice nada sobre generalización.
- **Corrección:** poda por complejidad de costo con $\alpha$ elegido por CV (`ccp_alpha` ≈ 0,0026): 4 niveles, 9 hojas, AUC 0,84 en Train y 0,85 en Test. La regla del nodo raíz (`appr_1s ≤ 3,5`) es simple y comunicable.

### Experimento fallido 2 — Naive Bayes (independencia condicional violada)
- **Qué se probó:** `GaussianNB` sobre las variables numéricas.
- **Qué falló:** buen ranking pero probabilidades sobreconfiadas (Brier 0,19 en CV, la peor log-loss del torneo). Dentro de la clase 0, `enr_1s` y `appr_1s` correlacionan 0,90; dentro de la clase 1, `appr_1s` y `grade_1s`, 0,77 §3.1.
- **Qué se aprendió:** la correlación que importa para NB es la **condicional a la clase**, no la marginal; NB "cuenta dos veces" la información redundante.
- **Corrección:** recalibración isotónica (Brier en Test 0,174 → 0,150), sin cambiar el AUC; NB queda como referencia, no como modelo final.

### Experimento fallido 3 — Modelo "casi perfecto" con información posterior al abandono (leakage temporal)
- **Qué se probó:** predecir `dropout` usando también las variables del 2º semestre y cuotas/deuda.
- **Qué falló:** AUC del Logit 0,93, pero esas variables pueden ser **consecuencia** del abandono; el modelo no sería usable en el momento de decidir.
- **Qué se aprendió:** "mejor AUC" no implica "mejor modelo" si la información no existe cuando hay que decidir.
- **Corrección:** escenarios A (AUC 0,78), B (0,89) y C (0,93, cota superior no operativa). Además se verificó que B no depende de abandonos del 1er semestre: restringiendo a inscriptos en el 2º semestre el AUC se mantiene (0,896) §3.4. El 2º semestre se excluye del DAG causal.

### Experimento fallido 4 — Ajuste causal con "malos controles"
- **Qué se probó:** estimar el efecto de la beca agregando mediadores ($M$) o el collider ($C$ = `fees_ok`).
- **Qué falló:** el efecto cambia a −11,3 pp (con $M$) y −13,8 pp (con $C$) respecto de −16,8 pp con el conjunto backdoor $Z$ §4.2. Con $M$ se bloquea parte del efecto; con $C$ se abre un camino espurio.
- **Qué se aprendió:** que el coeficiente cambie no lo hace "más correcto"; el DAG dicta qué ajustar.
- **Corrección:** el conjunto de ajuste es solo $Z$ (covariables basales); esas especificaciones se muestran únicamente como ilustración.

### Otros tropiezos menores (opcionales)
- **Matriz de diseño singular** en los Odds Ratios: `Daytime/evening attendance` es combinación lineal exacta de dos dummies de carrera → se excluye de esa regresión §3.1.
- **Positividad débil en IPW:** propensity mínimo de 0,001, 14 % fuera de [0,05; 0,95], ESS de tratados ≈ 400 de 1.099 → se restringe a e ∈ [0,1; 0,9] (−16,5 pp, similar) §4.3.
- **Sesgo de MDI:** una variable continua de ruido puro quedó 6ª de 79 por MDI y última por permutación §3.3.

---

## Entrada 4 — Formalización del debate causal

**Responsable:** Backend & ML / Causal Engineer · **Firma:** *[completar]*

### 4.1 Definición causal
- **Tratamiento $T$:** ser becario (binario). **Resultado $Y$:** abandono. **Estimando:** ATE = $E[Y(1)-Y(0)]$, reportado en puntos porcentuales.
- **Confusores observables $Z$:** 55 covariables basales (edad, sexo, nota de admisión y previa, carrera, modo de ingreso, educación de los padres, contexto macro, etc.).
- **Mediador $M$:** rendimiento del 1er semestre (`appr_1s`, `grade_1s`). **Collider $C$:** `fees_ok`. **No observado $U$:** necesidad económica, motivación, situación laboral.

### 4.2 Justificación de cada arco del DAG

| Arco | Justificación | Amenaza / alternativa |
|---|---|---|
| $Z \to T$ | La asignación de becas depende de características previas (edad, situación familiar, carrera, modo de ingreso) | Plausible; las observadas explican poco del tratamiento (la educación de los padres, 4,0 % de $R^2$ parcial) |
| $Z \to Y$ | Contexto, edad y preparación previa influyen en la permanencia | Plausible |
| $T \to Y$ | Efecto directo de aliviar la restricción económica | Es el efecto de interés |
| $T \to M$ | La beca puede liberar tiempo de trabajo y mejorar el rendimiento | Hipótesis de mecanismo, no verificada |
| $M \to Y$ | Desaprobar desalienta o hace perder la regularidad o la renovación de la beca | También compatible con causas comunes no observadas o con $Y \to M$ (abandono que empieza durante el semestre); si existiera $U \to M$, $M$ sería además un collider |
| $T \to C \leftarrow Y$ | Un becario se atrasa menos con las cuotas y quien abandona deja de pagar | Si `fees_ok` fuera un indicador *previo* de situación económica sería confusor; la documentación no permite decidirlo → se excluye de $Z$ |
| $U \to T,\ U \to Y$ | La beca se asigna por necesidad/mérito y esas mismas condiciones afectan la permanencia | **No hay forma de verificarlo con estos datos** |

**Criterio backdoor.** $Z$ no contiene descendientes de $T$ y bloquea los caminos de puerta trasera; se verificó por d-separación (§4.1) y de forma independiente con `identify_effect` de DoWhy, que devuelve exactamente $Z$ (sin $M$ ni $C$). Las variables del 2º semestre quedan fuera del DAG porque pueden ser consecuencia del abandono.

### 4.3 Variables latentes y plausibilidad
Con $U$ en el grafo **ningún conjunto de variables observadas es un ajuste válido**: la identificación depende íntegramente del supuesto de ignorabilidad condicional, que no es verificable. Si la beca se asigna por ingresos del hogar (que el dataset no mide), el supuesto es dudoso.

### 4.4 Resultados y qué amenaza a cada uno

| Estimador | Efecto (pp) | Nota |
|---|---|---|
| Ingenuo $Y \sim T$ | −26,5 | Incluye confusión observada |
| Regresión (backdoor, $Z$) | −16,8 | Promedio ponderado por $e(1-e)$ |
| IPW (estabilizado) | −16,0 (IC bootstrap −21,2 a −11,9) | Balance: \|SMD\| máx. 0,49 → 0,14 |
| AIPW | −18,4 (IC −21,2 a −15,6) | Apunta al ATE |
| LinearDML (`X=None`) | −16,5 | Promedio ponderado por $e(1-e)$ |
| CausalForestDML | −18,4 (IC −29,2 a −7,6) | Apunta al ATE |
| ⚠ Con $M$ / ⚠ con $C$ | −11,3 / −13,8 | Malos controles, solo ilustrativo |

### 4.5 Amenazas a la validez interna
1. **Ignorabilidad condicional** (la principal). Cuantificada con el *robustness value* de Cinelli–Hazlett: $RV_1 = 0{,}150$ y $RV_{1,\alpha} = 0{,}124$. Un confusor no observado necesitaría un $R^2$ parcial mayor a ~15 % con $T$ **y** con $Y$ para anular el efecto; los confusores observados más fuertes llegan a 4,0 % (educación de los padres, con $T$) y 4,3 % (carrera, con $Y$). Es una referencia orientativa: un confusor asimétrico o mucho más fuerte que cualquier variable medida (necesidad económica) no queda descartado.
2. **Positividad.** 14 % de los casos fuera de [0,05; 0,95]; solo 14 becarios entre los 629 con $e<0{,}05$ (edad media 31). La estimación para mayores de 25 años (solo 102 becarios) es en buena parte extrapolación.
3. **Temporalidad.** $Z$ debe ser previo a la beca; si la beca se otorga o renueva según el rendimiento, el rendimiento no es un confusor previo sino un mediador, y el DAG estático no representa esa dinámica.
4. **Consistencia / SUTVA.** "Beca" se trata como un tratamiento único; puede haber versiones distintas (monto, tipo) e interferencia entre estudiantes.
5. **Censura.** `Enrolled` no tiene resultado definitivo; se hace una sensibilidad comparando solo Dropout vs Graduate (§4.7), que cambia la población y el estimando.
6. **Refutaciones.** Las tres pruebas se aprueban (placebo ≈ 0; causa común aleatoria y subconjunto dentro del IC), pero solo muestran que la estimación no es frágil frente a ruido y submuestras; **no prueban que $U$ no exista ni que el DAG sea correcto**.

### 4.6 Heterogeneidad: qué se sostiene y qué no
La única heterogeneidad con respaldo formal es la **edad** (respecto de ≤ 20 años: −9,1 pp adicionales para 21–25 y −17,0 pp para > 25; $p = 0{,}001$, sobrevive a Bonferroni). Género ($p = 0{,}10$) y nota de admisión ($p = 0{,}76$) no muestran diferencias claras. Como el solapamiento es pobre justo en las edades altas, **no se recomienda focalizar becas con estos datos**; la heterogeneidad por edad queda como hipótesis a evaluar con un diseño más sólido. Además, el CATE mide abandono evitado, no costo-efectividad (falta el costo por beca).

### 4.7 Conclusión del debate
Se acepta el ATE de aproximadamente **−16 a −18 pp** como estimación *condicional a los supuestos*, no como efecto probado. La incertidumbre estadística (IC) no incluye la incertidumbre de identificación. Y la variable más importante del Random Forest (`appr_1s`) **no es una palanca**: es un resultado, probablemente mediador o síntoma de causas comunes no observadas, y forzarla (p. ej. bajando la exigencia) rompería su relación con el abandono (ley de Goodhart).

---

## Entrada 5 — Trazabilidad y uso ético de asistentes de IA

**Responsable:** QA & Validation Engineer · **Firma:** *[completar]*

> ⚠️ **Esta entrada tiene que reflejar lo que realmente hizo el equipo.** Lo que sigue es un borrador con lo que se puede reconstruir de la colaboración con Claude; **confirmen cada punto, agreguen sus propios prompts y errores, y borren lo que no corresponda.** No incluyan como "detectado por el equipo" algo que no detectaron ustedes.

### 5.1 Herramientas utilizadas
- **Claude (Anthropic):** borrador inicial del notebook (Fases 1–4) a partir del enunciado y de `data.csv`, y borrador de esta bitácora.
- *[Completar: otras herramientas (ChatGPT, Gemini, Copilot…), quién las usó y para qué.]*

### 5.2 Prompts de diseño utilizados
1. *"Me ayudarías con este trabajo"* (se adjuntaron el enunciado y `data.csv`).
2. *"Hacelo en lo posible de manera entendible y no muy extensa, hacé todas las fases del notebook."*
3. *"¿Qué es lo que hay que hacer de la bitácora?"* y *"ayudame a hacer la bitácora para agregar al repo."*
4. *[Completar: prompts posteriores con los que se refinó el notebook y las demás tareas.]*

### 5.3 Alucinaciones o errores lógicos del borrador asistido por IA

| # | Error del borrador | Por qué es un error | Corrección en el notebook final |
|---|---|---|---|
| 1 | Usaba variables del 2º semestre y `fees_ok`/`debtor` para predecir y las trataba como mediadores en el DAG | **Leakage temporal**: pueden ser consecuencia del abandono | Escenarios A/B/C (§3.0) y 2º semestre fuera del DAG (§4.1) |
| 2 | Decía que los ceros eran alumnos que "no rindieron nada" | Más de la mitad (51 % y 54 %) tenía al menos una evaluación; `nota==0` ⇔ `aprobadas==0` | Se reinterpreta como "nota no definida" (§1.1) |
| 3 | Concluía "casos reales, no errores de medición" sin mirar los registros | Afirmación no verificada | Inspección de las 10 más influyentes y sensibilidad excluyéndolas (§2.3) |
| 4 | Elegía el modelo comparando en **Test** | Se contamina la evaluación final | Selección por CV en Train antes de mirar Test (§3.2) |
| 5 | Leía las curvas de CATE por nota de admisión como "más beneficio en notas bajas" | El contraste formal no lo sostiene ($p = 0{,}76$) | Solo se sostiene la edad; no se recomienda focalizar (§4.4) |
| 6 | Presentaba el coeficiente de regresión como ATE y atribuía "~8 pp del efecto a través del rendimiento" por diferencia de especificaciones | La regresión estima un promedio ponderado por $e(1-e)$; la diferencia entre especificaciones no identifica un efecto mediado | Se agrega AIPW y se aclara que los ajustes con $M$/$C$ son ilustrativos (§4.2, §4.4) |
| 7 | Interpretaba "las 3 refutaciones pasan" como validación del modelo | Las refutaciones no detectan confusión no observada | Se aclara su alcance y se agrega sensibilidad (robustness value, §4.6) |

*[Confirmar con el equipo cuáles detectaron ustedes y cómo, y agregar los que encontraron en otras herramientas.]*

### 5.4 Pruebas determinísticas para refutarlos
Propuesta para la carpeta `/tests` (QA debe implementarlas, correrlas y reportar el resultado `[APROBADO]` / `[BLOQUEADO]`):

| Test (`pytest`) | Qué verifica | Error que refuta |
|---|---|---|
| `test_no_overlap_train_test` | Los índices de Train y Test son disjuntos y la prevalencia de abandono se conserva | Contaminación Train/Test |
| `test_scaler_pca_fit_on_train_only` | La media del `StandardScaler` coincide con la de Train, no con la de toda la muestra | Leakage en PCA (#4) |
| `test_scenario_B_has_no_2nd_semester_vars` | Ninguna columna `*_2s`, `fees_ok` ni `debtor` en las features del escenario B | Leakage temporal (#1) |
| `test_backdoor_set_excludes_M_and_C` | El conjunto de ajuste de DoWhy es exactamente $Z$ y no incluye mediadores ni collider | Malos controles (#6) |
| `test_zero_grade_iff_zero_approved` | `nota == 0` si y solo si `aprobadas == 0` en ambos semestres | Interpretación de ceros (#2) |
| `test_placebo_effect_near_zero` | El efecto placebo es < 25 % del efecto original | Fragilidad de la estimación (#7) |

### 5.5 Postura del equipo sobre el uso de IA
Toda salida de IA se trató como **borrador a verificar**: los números salen de las corridas del notebook, y las afirmaciones causales se revisan contra el DAG y los supuestos de identificación antes de aceptarlas.

---

## Registro de firmas y *Quality Gate*

| Rol | Nombre | Veredicto QA sobre el estado final |
|---|---|---|
| Project Lead & Scrum Master | *[completar]* | — |
| Backend & ML / Causal Engineer | *[completar]* | — |
| Frontend & UI/UX Engineer | *[completar]* | — |
| QA & Validation Engineer | *[completar]* | `[APROBADO]` / `[BLOQUEADO]` |
