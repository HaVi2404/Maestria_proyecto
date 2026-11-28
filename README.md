# Chatbot LLM + RAG para consultas estadísticas de encuestas

Chatbot basado en un LLM con recuperación aumentada de generación (RAG) que traduce preguntas en lenguaje natural en código Python ejecutable para calcular cifras estadísticas verificables sobre microdatos de encuestas, validado con la ENAHO y adaptable a bases propias de Arellano.

## Autor

| Nombre | GitHub | Correo |
|---|---|---|
| [Haeidy Vilcapaza Huaman] | [@HaVi2404] | [haeidy.vilcapaza.h@uni.pe] |

*Proyecto de Investigación II — Maestría en Inteligencia Artificial.*

## Dataset

- **Fuente:** Encuesta Nacional de Hogares (ENAHO), elaborada por el Instituto Nacional de Estadística e Informática (INEI) del Perú. Microdatos públicos disponibles en: https://proyectos.inei.gob.pe/microdatos/
- **Descripción breve:** encuesta de hogares con módulos temáticos (características de la vivienda, empleo, ingresos, gasto, educación, salud, entre otros). El subconjunto usado en la Fase 1 corresponde al módulo Características de los miembros del hogar (módulo 02, archivo `Enaho01-2024-200.sav`).
- **Fecha y versión usada:** ENAHO 2024. Fecha de descarga: 02/10/2026.
- **Ponderación:** las cifras se expanden con el factor de expansión de la persona (`FACTOR07` en el módulo 200). Verificar el nombre exacto en el diccionario de cada módulo.
- **Fase 2 (futura):** base propia de Arellano (datos de investigación de mercado), a incorporar una vez definido el acceso y el diccionario de variables correspondiente. No se documenta aquí por tratarse de datos comerciales confidenciales.

## Requisitos

- Python 3.10 o superior.
- [Ollama](https://ollama.com) instalado y en ejecución en `http://localhost:11434`, con los modelos a evaluar descargados:

```bash
ollama pull gemma2:9b
ollama pull qwen2.5:7b
```

- Instalar dependencias desde la raíz del repositorio:

```bash
pip install -r requirements.txt
```

Dependencias principales: `pandas`, `numpy`, `pyreadstat`, `scikit-learn`, `ollama`, `matplotlib`, `jupyter`.

## Estructura del repositorio

```
.
├── data/
│   ├── raw/              # Datos originales: microdatos de la ENAHO tal como se descargan
│   ├── interim/          # OPCIONAL (p. ej. preguntas_evaluacion.csv)
│   └── processed/        # Datos listos para el modelo
├── notebooks/            # Exploración de datos y prototipos
│   ├── EDA.ipynb
│   ├── Feature_enginnering.ipynb
│   ├── Baseline_notebook.ipynb
│   ├── Baseline_notebook_hiperparametros.ipynb
│   └── Sprint2_avance.ipynb
├── src/                  # Código fuente del pipeline (RAG, generación de código, ejecución/validación)
├── logs/                 # Registro por consulta: pregunta, esquema recuperado, código generado/ejecutado,
│                         # resultado, tiempo y costo (para evaluación y reproducibilidad)
├── requirements.txt
└── README.md
```

## Arquitectura del pipeline

```
pregunta ─► retriever ─► variables ─► generador ─► validador AST ─► ejecución ─► respuesta ─► log JSONL
            (RAG)        recuperadas   (LLM)        (lista blanca)   restringida   trazable
```

| Etapa | Descripción |
|---|---|
| **Retriever** | Un documento por variable (nombre, etiqueta, categorías y sinónimos). Búsqueda híbrida: BM25 + TF-IDF de n-gramas de caracteres, fusionados con RRF. Solo las top-k variables llegan al prompt. |
| **Generador** | El LLM (vía Ollama) produce código pandas y lo asigna a `resultado`. Si la variable necesaria no está en el dataframe, responde `NO_IDENTIFICADA`. |
| **Validador** | Análisis con `ast`: sin imports, funciones, bucles ni acceso a archivos; solo asignaciones; `df` es de solo lectura; solo métodos y nombres permitidos; las columnas citadas deben existir. |
| **Ejecución** | `exec` con builtins limitados y timeout. Hasta 2 reintentos pasando el error al generador. |
| **Respuesta** | Cifra ponderada, variable(s) fuente con su etiqueta, módulo y año, y el código ejecutado. La cifra proviene solo del resultado calculado. |
| **Log** | Un registro JSONL por consulta (ver abajo). |

### Formato del log

Cada línea de `logs/sprint2_consultas.jsonl` contiene: `id`, `timestamp`, `pregunta`, `modelo`, `prompt_version`, `ponderador`, `recuperadas` (variable, módulo, score), `intentos` (código y error de cada uno), `codigo`, `resultado`, `estado` (`ok`, `no_identificada` o `error`), `tiempos` por etapa (retrieval, generación, ejecución, respuesta, total) y `respuesta`.

## Uso

Ejemplo de consulta y respuesta:

```
PREGUNTA: ¿Cuál es la edad promedio de los hijos?
Resultado (cifras ponderadas con FACTOR07): <cifra>
Variable(s) fuente: P208A: ¿Qué edad en años cumplidos tiene? (módulo 02, ENAHO 2024)
Código ejecutado:
  d = df[(df['P203'] == 3.0)]
  d = d[d['P208A'].notna()]
  resultado = round(float(np.average(d['P208A'], weights=d['FACTOR07'])), 3)
```

## Evaluación

- **Retriever (sin LLM):** Recall@1/3/5 y MRR, con ablación de sinónimos y comparación BM25 / TF-IDF / híbrido.
- **End-to-end:** ejecución sin error (marcada solo tras ejecutar), exactitud numérica frente a un gold calculado de forma independiente, abstención correcta en preguntas fuera de alcance, reintentos y latencia por etapa.
- **Comparación de modelos:** `gemma2:9b` frente a `qwen2.5:7b` con el mismo pipeline.

## Resultados esperados (mínimos) para el baseline

El pipeline debe ser capaz de:

- Recibir una pregunta en lenguaje natural sobre una cifra de la ENAHO.
- Recuperar (vía RAG) las variables/etiquetas del diccionario de la encuesta más relevantes para esa pregunta.
- Generar, con el LLM, un fragmento de código Python (pandas) que calcule la cifra solicitada.
- Ejecutar ese código sobre el dataframe de microdatos y validar que corra sin errores.
- Devolver una respuesta en lenguaje natural con la cifra obtenida, el código ejecutado y la referencia a la variable/fuente usada.
- Registrar, por cada consulta, la pregunta, el esquema recuperado, el código generado/ejecutado, el resultado y el tiempo de respuesta, para fines de evaluación y reproducibilidad.

## Estado del proyecto

| Resultado mínimo | Estado |
|---|---|
| Pregunta en lenguaje natural | Implementado |
| Recuperación vía RAG | Implementado (BM25 + n-gramas + RRF); pendiente evaluar con el diccionario real completo y añadir embeddings densos (`bge-m3`) |
| Generación de código pandas | Implementado con Ollama; **pendiente validar con gemma2:9b y qwen2.5:7b sobre datos reales** |
| Ejecución y validación | Implementado (AST, builtins limitados, timeout, reintentos) |
| Respuesta con cifra, código y fuente | Implementado |
| Registro por consulta | Implementado (JSONL) |

**Pendiente:** conjunto de evaluación de 50 o más preguntas con gold independiente, operaciones adicionales (mediana, suma, porcentaje con filtro), contraste de al menos 5 cifras con las publicadas por INEI, modularización del notebook en `src/` y preparación de la interfaz de diccionario para la base de Arellano.

## Limitaciones conocidas

- El alcance actual del módulo 02 es de frecuencias, promedios y conteos; las preguntas que requieren otros módulos devuelven `no_identificada`.
- La unión de módulos (persona/hogar) aún no está integrada al pipeline.
