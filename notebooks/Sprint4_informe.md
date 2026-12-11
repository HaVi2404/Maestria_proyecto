# Sprint 4 · Consolidación experimental (primera corrida)

**Asistente RAG + LLM (`gemma2:9b`) sobre ENAHO 2024, módulo 200** · Proyecto de Investigación II

---

## 1. Resumen

| | Sprint 3 (C1, referencia) | Sprint 4 (C6, configuración completa) |
|---|---|---|
| Exactitud global en TEST (n = 32) | **0.09** | **0.66** · Δ +0.56 [+0.38, +0.75] |
| Exactitud en DEV, preguntas respondibles (n = 17) | 0.12 [0.03, 0.34] | 0.76 [0.53, 0.90] |
| Errores silenciosos / ejecutadas, DEV | 0.75 | 0.19 |
| Abstención correcta, DEV (n = 6) | 0.33 | 1.00 |
| Latencia mediana, DEV | 5.1 s | 4.0 s |
| Estabilidad (5 semillas, TEST) | | 0.669 ± 0.017 |

**Mensaje principal:** el cuello de botella no era el retriever (top-5 = 10/10) sino la generación y la forma de evaluar. Cuatro cambios baratos en el prompt y el pipeline, sin cambiar de modelo, elevan la exactitud de 0.09 a 0.66 y reducen los errores silenciosos.

---

## 2. Punto de partida (Sprint 3)

- Ejecución sin error 8/9, pero **exactitud 0/9** [0.00, 0.30]: ejecutar no era acertar.
- 7 de 8 respuestas ejecutadas eran incorrectas sin avisar (**errores silenciosos**).
- El evaluador también falseaba el resultado: el gold de "edad de los hijos" devolvía NaN y los conteos se comparaban contra un `dict`.
- Sin abstención correcta: para "ingreso promedio" el LLM usó una columna no cargada (`I524A1`).

---

## 3. Qué se hizo

| ID | Mejora | Ataca |
|---|---|---|
| M0 | Evaluador tolerante y benchmark ampliado (55 preguntas, plantillas + paráfrasis, split dev/test por plantilla) | Gold inválido y formato |
| M1 | Tipo de variable y % de vacíos en el prompt, más few-shot con placeholders | Promedio sobre categóricas, falta de agrupación |
| M2 | Postcheck: rechaza NaN y forma incorrecta, y reintenta con feedback | Errores silenciosos |
| M3 | Filtro por metadatos (`en_df`) y abstención determinística | Alucinación de columnas |
| M4 | Plan JSON: el LLM devuelve una especificación y el código sale de una plantilla | Ponderación y semántica |

---

## 4. Experimento: ablación del pipeline (DEV)

Mismo benchmark, split y `temperature=0` en todas las configuraciones. Referencia: C1.

| Config | Ejecución | **Exactitud** [IC95] | Abstención | Silenciosos | Latencia mediana | Reintentos |
|---|---|---|---|---|---|---|
| C1 referencia (Sprint 3) | 0.47 | **0.12** [0.03, 0.34] | 0.33 | 0.75 | 5.1 s | 1.13 |
| C2 + tipos | 0.76 | 0.24 [0.10, 0.47] | 1.00 | 0.62 | 3.3 s | 0.48 |
| C3 + tipos + few-shot | 0.88 | **0.71** [0.47, 0.87] | 1.00 | 0.20 | 4.4 s | 0.17 |
| C4 + filtro `en_df` | 0.59 | 0.18 [0.06, 0.41] | 1.00 | 0.70 | 4.1 s | 0.78 |
| C5 + postcheck | 0.18 | 0.12 [0.03, 0.34] | 0.33 | 0.33 | 5.9 s | 1.57 |
| **C6 completa** | **0.94** | **0.76** [0.53, 0.90] | 1.00 | 0.19 | 4.0 s | 0.17 |
| C7 plan JSON | 0.65 | 0.53 [0.31, 0.74] | 1.00 | 0.18 | 3.0 s | 0.52 |

**Lectura**
- **El mayor aporte viene del few-shot junto con los tipos de variable** (0.12 → 0.71).
- **El filtro `en_df` es lo que arregla la abstención** (0.33 → 1.00), pero no mejora la exactitud por sí solo.
- **El postcheck solo no ayuda:** convierte errores silenciosos en errores visibles, así que la ejecución baja y la exactitud no cambia. Funciona cuando el prompt ya guía al modelo (C6).
- **Text-to-spec (C7) es más rápido y consistente, pero menos exacto** que generar código con el prompt completo (0.53 vs 0.76 en DEV).

---

## 5. Resultado final en TEST (C1 vs. C6)

Δ con IC95 por bootstrap sobre plantillas.

| Slice (intención) | n | C1 | C6 | Δ [IC95] |
|---|---|---|---|---|
| **Global** | 32 | 0.094 | **0.656** | **+0.56 [+0.38, +0.75]** |
| Distribución | 8 | 0.00 | 0.75 | +0.75 [+0.25, +1.00] |
| Fuera de alcance | 8 | 0.00 | 0.88 | +0.88 [+0.62, +1.00] |
| Filtro + promedio | 4 | 0.75 | 1.00 | +0.25 [0.00, +0.50] |
| Conteo | 4 | 0.00 | 0.50 | +0.50 |
| Cruce | 4 | 0.00 | 0.25 | +0.25 [0.00, +0.50] |
| Promedio por grupo | 4 | 0.00 | 0.25 | +0.25 [0.00, +0.50] |

**Estabilidad:** exactitud 0.669 ± 0.017 en 5 semillas (mín. 0.656, máx. 0.688), con `temperature=0.3`.

---

## 6. Análisis de errores y slicing

### Taxonomía de causas (Sprint 3)

| Causa | Ejemplo | Mitigación aplicada |
|---|---|---|
| Promedio sobre variable categórica | `np.average` sobre códigos de `P203` | M1 tipos + few-shot |
| Sin ponderar o forma distinta | `value_counts()[2]` | M1 + evaluador tolerante |
| Sin agrupación | "Edad promedio por sexo" → un solo promedio | M1 + M2 |
| NaN no tratado | `np.average` sin `dropna` → `nan` marcado como `ok` | M2 postcheck |
| Validador bloquea código legítimo | `.apply(lambda …)` | few-shot, plan JSON |
| No abstiene | usa una columna fuera del df | M3 |
| Gold inválido | gold con NaN | M0 |

### Slices problemáticos

Slicing por sexo o región no aplica a esta tesis, porque la métrica mide la respuesta del sistema, no un modelo sobre personas. Los slices son tipos de pregunta, tipo de variable, presencia de NaN y posición del retriever.

| Slice | Baseline (C1) | Causa | Con C6 (TEST) | Estado |
|---|---|---|---|---|
| Distribución / cruce | 0/4 en Sprint 3 | promedio de códigos categóricos | 0.75 / 0.25 | distribución resuelta; cruce pendiente |
| Conteo | 0/2 | sin ponderar | 0.50 | parcial |
| Promedio por grupo | 0/2 | falta `groupby` | 0.25 | pendiente |
| Fuera de alcance | 0/1 | columna no cargada | 0.88 | resuelto con `en_df` |

Los slices pendientes tienen n = 4: son hipótesis, no conclusiones.

---

## 7. Hipótesis

| Hipótesis | Resultado |
|---|---|
| **H1:** C6 sube la exactitud en distribución/cruce a ≥ 60 % sin latencia > +30 % | **Cumplida** para distribución (0.75 en TEST); la latencia baja (5.1 → 4.0 s). Cruce sigue débil. |
| **H2:** el filtro `en_df` lleva la abstención a ≥ 90 % | **Sin confirmar:** 1.00 en DEV (n = 6) y 0.88 en TEST (n = 8); con ese n el IC no permite afirmar ≥ 90 %. |
| **H3:** el plan JSON iguala o supera a C6 | **Rechazada en DEV** (0.53 vs 0.76). Es un resultado negativo válido: gana velocidad y consistencia, pierde exactitud. |

---

## 8. Limitaciones y observaciones de la corrida

- Los slices pendientes tienen n = 4, y las abstenciones, n = 6 a 8: los IC son anchos.
- El few-shot enseña las mismas intenciones del benchmark; la generalización a intenciones nuevas no está probada.
- **C0 (sin RAG) dio 0.00 de ejecución con 13 ms de latencia.** Indica un fallo previo a la llamada al LLM, no un resultado del modelo. No se interpreta y queda por diagnosticar.
- **El control heurístico dio 0.22 de exactitud con datos reales**, así que no sirve como cota. Queda por diagnosticar si lo limita el retriever o el evaluador.
- En TEST no hay preguntas de la intención `promedio`: la única plantilla cayó entera en DEV.
- Un solo modelo (`gemma2:9b`), una sola base (ENAHO 2024, módulo 200).

---

## 9. Trabajo pendiente

- Diagnosticar C0 y el control heurístico.
- Revisar los fallos restantes de C6 en cruce, promedio por grupo y conteo.
- Aumentar el n por slice (≥ 8) y las preguntas fuera de alcance para confirmar H2.
- Probar sensibilidad al top-k y un modelo menor.

---

## 10. Evidencia y reproducibilidad

- Notebook: `Sprint4_analisis_errores_slicing.ipynb` (primera versión ejecutada, con el Sprint 3 incluido).
- Resultados por pregunta: `sprint4_resultados.csv`.
- Log de consultas: `sprint2_consultas.jsonl`.
- Comparación bajo el mismo benchmark, las mismas métricas y el mismo protocolo; TEST se evaluó una sola vez.
