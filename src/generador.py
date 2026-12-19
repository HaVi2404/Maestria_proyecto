"""Generación de código pandas: prompt, LLM (Ollama), generador heurístico y utilidades de modelo."""
import re
import pandas as pd
from src import estado as S
from src.config import MODELO, PESO
from src.retriever import normalizar, tokens


def ollama_disponible():
    try:
        from ollama import chat

        return True
    except Exception:
        return False


def contexto_variables(recuperadas, vlabels, max_cats=15):
    bloques = []
    for _, r in recuperadas.iterrows():
        cats = "; ".join(f"{k:g}={v}" for k, v in list(vlabels.get(r.variable, {}).items())[:max_cats])
        bloques.append(f"- {r.variable} (módulo {r.modulo}, en_df={r.en_df}): {r.etiqueta}. Categorías: {cats or 'n/a'}")
    return "\n".join(bloques)


def construir_prompt(pregunta, recuperadas, error_previo=None):
    p = f"""Eres un asistente que calcula cifras de la ENAHO con pandas.
Dispones de un DataFrame `df` (módulo 200, una fila por persona) y de `pd`, `np`.
Usa SOLO estas variables recuperadas:
{contexto_variables(recuperadas, S.VLABELS)}

Reglas:
1. Devuelve únicamente código Python, sin imports ni explicaciones.
2. Asigna el resultado final a la variable 'resultado'.
3. Pondera SIEMPRE con df['{PESO}'] (media ponderada con np.average, frecuencias con suma del factor).
4. Si el codigo usa np.average, filtra primero con dropna las variables involucradas y el ponderador para eliminar vacíos. Por ejemplo: d = df[['P208A', 'FACPOB07']].dropna()
5. No uses open, eval, exec, os, sys ni acceso a archivos o red.
6. No modifiques `df`;crea una copia de ser necesario, trabaja sobre `d = df[...]`.
7. Si es necesario filtrar la base asegurarse que el filtro también se realice al ponderador.
8. Si la variable necesaria no está en el DataFrame, responde exactamente: NO_IDENTIFICADA

PREGUNTA: {pregunta}"""
    if error_previo:
        p += f"\n\nTu intento anterior falló con este error, corrígelo:\n{error_previo}"
    return p


def llm_ollama(pregunta, recuperadas, error_previo=None):
    from ollama import chat
    r = chat(
        model=MODELO,
        messages=[{"role": "system", "content": "Responde solo con código Python."},
                  {"role": "user", "content": construir_prompt(pregunta, recuperadas, error_previo)}],
        options={"temperature": 0})
    cod = r.message.content.strip()
    return re.sub(r"^```(?:python)?|```$", "", cod, flags=re.M).strip()


def detectar_operacion(q):
    q = normalizar(q)
    if re.search(r"\b(promedio|media)\b", q): return "promedio"
    if re.search(r"\b(distribucion|porcentaje|proporcion|frecuencia)\b", q): return "frecuencia"
    if re.search(r"\b(cuantos|cuantas|numero de|cantidad de|total de)\b", q): return "conteo"
    return None


def detectar_filtros(q, candidatas, excluir):
    """Busca etiquetas de categoría mencionadas en la pregunta (por raíz)."""
    tq = tokens(q)
    filtros = []
    for v in candidatas:
        if v in excluir: continue
        for cod, et in S.VLABELS.get(v, {}).items():
            for tk in tokens(et):
                if len(tk) >= 4 and any(w.startswith(tk[:6]) and len(w) >= 4 for w in tq):
                    filtros.append((v, cod)); break
            else:
                continue
            break
    return filtros[:2]


def plan_heuristico(pregunta, recuperadas):
    op = detectar_operacion(pregunta)
    en_df = recuperadas[recuperadas.en_df]
    if op is None:
        return {"operacion": "no_identificada", "motivo": "operación no reconocida"}
    # Variable principal: mejor candidata; si no está en el df, abstención
    if op in ("promedio", "frecuencia") and not recuperadas.empty and not recuperadas.iloc[0].en_df:
        r0 = recuperadas.iloc[0]
        return {"operacion": "no_identificada",
                "motivo": f"la variable más relevante ({r0.variable}, módulo {r0.modulo}) no está en el dataframe cargado"}
    grupo, var_directa = None, None
    m = re.search(r"\bpor ([a-záéíóúñ ]+?)(?:\?|$|,)", pregunta.lower())
    if m:
        g = S.RET.buscar(m.group(1), k=1)
        if g.iloc[0].en_df:
            if op == "frecuencia" and re.match(r"^\W*distribuci[oó]n\s+por\b", pregunta.lower()):
                var_directa = g.iloc[0].variable       # "distribución por X": X es la variable
            else:
                grupo = g.iloc[0].variable
    var = None
    if op == "promedio":
        cand = [v for v in en_df.variable if pd.api.types.is_numeric_dtype(S.df[v]) and v not in S.VLABELS and v != PESO]
        var = cand[0] if cand else None
    elif op == "frecuencia":
        cand = [v for v in en_df.variable if v in S.VLABELS and v != grupo]
        var = var_directa or (cand[0] if cand else None)
    if op in ("promedio", "frecuencia") and var is None:
        return {"operacion": "no_identificada", "motivo": "sin variable adecuada entre las recuperadas"}
    filtros = detectar_filtros(pregunta, en_df.variable.tolist(), {var, grupo})
    if op == "frecuencia" and var and not filtros:
        pass
    return {"operacion": op, "variable": var, "group_by": grupo, "filtros": filtros}


def plan_a_codigo(plan):
    if plan["operacion"] == "no_identificada":
        return "NO_IDENTIFICADA"
    L = []
    cond = " & ".join(f"(df['{v}'] == {c!r})" for v, c in plan["filtros"])
    L.append(f"d = df[{cond}]" if cond else "d = df")
    op, v, g = plan["operacion"], plan.get("variable"), plan.get("group_by")
    if op == "conteo" and not g:
        L.append(f"resultado = {{'n_muestra': int(len(d)), 'n_expandido': float(d['{PESO}'].sum())}}")
    elif op == "conteo":
        L.append(f"resultado = d.groupby('{g}')['{PESO}'].sum().round(0)")
    elif op == "promedio" and not g:
        L.append(f"d = d[d['{v}'].notna()]")
        L.append(f"resultado = round(float(np.average(d['{v}'].dropna(), weights=d['{PESO}'])), 3)")
    elif op == "promedio":
        L.append(f"d = d[d['{v}'].notna()]")
        L.append(f"d = d.assign(_wx=d['{v}'] * d['{PESO}'])")
        L.append(f"resultado = (d.groupby('{g}')['_wx'].sum() / d.groupby('{g}')['{PESO}'].sum()).round(3)")
    elif op == "frecuencia" and not g:
        L.append(f"t = d.groupby('{v}')['{PESO}'].sum()")
        L.append("resultado = (t / t.sum() * 100).round(2)")
    elif op == "frecuencia":
        L.append(f"t = d.groupby(['{g}', '{v}'])['{PESO}'].sum()")
        L.append("resultado = (t / t.groupby(level=0).transform('sum') * 100).round(2)")
    return "\n".join(L)


def llm_heuristico(pregunta, recuperadas, error_previo=None):
    return plan_a_codigo(plan_heuristico(pregunta, recuperadas))


def modo_llm():
    return f"Ollama · {MODELO}" if ollama_disponible() else "HEURÍSTICO (sin Ollama; no es un LLM)"


def generar_codigo(pregunta, recuperadas, error_previo=None):
    """Generador por defecto: Ollama si está disponible; si no, el heurístico."""
    return (llm_ollama if ollama_disponible() else llm_heuristico)(pregunta, recuperadas, error_previo)


def extraer_codigo(txt):
    """Misma extracción para los 3 modelos: bloque ```...``` si existe; si no, quita las líneas de cerca de código."""
    m = re.search(r"```(?:python|json)?[ \t]*\n(.*?)```", txt, flags=re.S)
    return (m.group(1) if m else re.sub(r"^```.*$", "", txt, flags=re.M)).strip()


def llm_chat(prompt, cfg, sistema="Responde solo con código Python.", formato=None):
    from ollama import chat
    opts = {"temperature": cfg.temperature}
    if cfg.seed is not None:
        opts["seed"] = cfg.seed
    kw = {"format": "json"} if formato == "json" else {}
    r = chat(model=cfg.modelo or MODELO, options=opts, **kw,
             messages=[{"role": "system", "content": sistema}, {"role": "user", "content": prompt}])
    return extraer_codigo(r.message.content)


def calentar(m):
    """Carga el modelo antes de medir, para que la latencia no incluya la carga en memoria."""
    from ollama import chat
    chat(model=m, messages=[{"role": "user", "content": "Responde: ok"}], options={"temperature": 0})


def descargar(m):
    """Libera la memoria del modelo antes de pasar al siguiente."""
    from ollama import chat
    chat(model=m, messages=[], keep_alive=0)
