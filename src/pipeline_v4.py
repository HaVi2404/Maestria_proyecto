"""Pipeline del Sprint 4: una bandera = un experimento de ablación (Cfg / CONFIGS)."""
import json, re, time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src import estado as S
from src.config import PESO
from src.estadistica import _vec
from src.generador import (construir_prompt, contexto_variables, detectar_operacion, llm_chat, llm_heuristico, plan_a_codigo)
from src.retriever import normalizar
from src.validador import CodigoNoPermitido, ejecutar_seguro


@dataclass(frozen=True)
class Cfg:
    nombre: str = "C1_ref_sprint3"
    motor: str = "ollama"        # "ollama" | "heuristico" (control sin LLM)
    rag: bool = True             # False = catálogo completo de columnas del df en el prompt (sin recuperación)
    k: int = 8
    tipos: bool = False          # M1: tipo de variable (categórica/numérica) y % de vacíos en el prompt
    fewshot: bool = False        # M2: patrones de código con placeholders (sin variables del benchmark)
    plan: bool = False           # M4: el LLM devuelve un plan JSON y el código sale de plan_a_codigo
    solo_en_df: bool = False     # M3: filtro por metadatos + abstención determinística
    postcheck: bool = False      # M2b: rechaza NaN / forma incorrecta y reintenta con feedback
    max_reintentos: int = 2
    modelo: str = None
    temperature: float = 0.0
    seed: int = None


CONFIGS = {c.nombre: c for c in [
    Cfg("C0_sin_RAG", rag=False),
    Cfg("C1_ref_sprint3"),
    Cfg("C2_+tipos", tipos=True),
    Cfg("C3_+tipos+fewshot", tipos=True, fewshot=True),
    Cfg("C4_+en_df", solo_en_df=True),
    Cfg("C5_+postcheck", postcheck=True),
    Cfg("C6_completa", tipos=True, fewshot=True, solo_en_df=True, postcheck=True),
    Cfg("C7_plan_JSON", plan=True, tipos=True, solo_en_df=True, postcheck=True),
    Cfg("CH_heuristico", motor="heuristico"),
]}


FEWSHOT = f"""Patrones válidos (reemplaza VAR_NUM, VAR_CAT, GRUPO y COD por variables y códigos reales):
# conteo de personas con VAR_CAT == COD
d = df[(df['VAR_CAT'] == COD)]
resultado = {{'n_muestra': int(len(d)), 'n_expandido': float(d['{PESO}'].sum())}}
# media ponderada de VAR_NUM por GRUPO
d = df[['VAR_NUM', 'GRUPO', '{PESO}']].dropna()
d = d.assign(_wx=d['VAR_NUM'] * d['{PESO}'])
resultado = (d.groupby('GRUPO')['_wx'].sum() / d.groupby('GRUPO')['{PESO}'].sum()).round(3)
# distribución porcentual de VAR_CAT
d = df[['VAR_CAT', '{PESO}']].dropna()
t = d.groupby('VAR_CAT')['{PESO}'].sum()
resultado = (t / t.sum() * 100).round(2)
# VAR_CAT dentro de cada GRUPO
t = df.groupby(['GRUPO', 'VAR_CAT'])['{PESO}'].sum()
resultado = (t / t.groupby(level=0).transform('sum') * 100).round(2)
"""


def contexto_tipado(rec):
    L = []
    for _, r in rec.iterrows():
        if not r.en_df:
            L.append(f"- {r.variable}: NO está en el dataframe (módulo {r.modulo})"); continue
        v = r.variable; vac = S.df[v].isna().mean() * 100
        if v in S.VLABELS:                tipo = f"CATEGÓRICA codificada: NO promediar; porcentajes = groupby + suma de {PESO}"
        elif pd.api.types.is_numeric_dtype(S.df[v]): tipo = "NUMÉRICA: media ponderada tras dropna"
        else:                           tipo = "texto"
        L.append(f"- {v}: {tipo}; vacíos={vac:.1f}%")
    return "\n".join(L)


def prompt_plan(pregunta, rec, error_previo=None):
    p = f"""Eres un asistente que interpreta preguntas sobre la ENAHO. Devuelve SOLO un JSON con esta forma:
{{"operacion": "conteo|promedio|frecuencia|no_identificada", "variable": "<VAR o null>", "group_by": "<VAR o null>", "filtros": [["<VAR>", <codigo>]]}}

Variables recuperadas:
{contexto_variables(rec, S.VLABELS)}
{contexto_tipado(rec)}

Reglas: 'frecuencia' = distribución porcentual de una variable categórica; 'promedio' solo para numéricas;
'conteo' cuenta personas (usa filtros); 'group_by' si la pregunta dice "por" o "según";
si la variable necesaria no está en el df, devuelve {{"operacion": "no_identificada"}}.

PREGUNTA: {pregunta}"""
    return p + (f"\n\nTu intento anterior falló: {error_previo}. Corrígelo." if error_previo else "")


def plan_json_a_codigo(txt):
    try:
        plan = json.loads(txt)
    except Exception as e:
        raise ValueError(f"JSON inválido: {e}")
    op = plan.get("operacion")
    if op == "no_identificada":
        return "NO_IDENTIFICADA"
    if op not in ("conteo", "promedio", "frecuencia"):
        raise ValueError(f"operacion no válida: {op}")
    if op in ("promedio", "frecuencia") and not plan.get("variable"):
        raise ValueError("falta 'variable'")
    for c in [plan.get("variable"), plan.get("group_by")] + [f[0] for f in plan.get("filtros") or []]:
        if c and c not in S.df.columns:
            raise CodigoNoPermitido(f"Columna inexistente en df: {c}")
    if op == "promedio" and plan["variable"] in S.VLABELS:
        raise ValueError("promedio sobre variable categórica: usa operacion 'frecuencia'")
    plan["filtros"] = [tuple(f) for f in plan.get("filtros") or []]
    plan.setdefault("group_by", None)
    return plan_a_codigo(plan)


def generar_v4(pregunta, rec, error_previo, cfg):
    if cfg.motor == "heuristico":
        return llm_heuristico(pregunta, rec, error_previo)
    if cfg.plan:
        return plan_json_a_codigo(llm_chat(prompt_plan(pregunta, rec, error_previo), cfg, "Responde solo con un JSON válido."))
    p = construir_prompt(pregunta, rec, error_previo)                    # prompt del Sprint 3
    if cfg.tipos:
        p = p.replace("\nReglas:", "\nTipos y vacíos de cada variable:\n" + contexto_tipado(rec) + "\n\nReglas:", 1)
    if cfg.fewshot:
        p = p.replace("\nPREGUNTA:", "\n" + FEWSHOT + "\nPREGUNTA:", 1)
    return llm_chat(p, cfg)


class ResultadoSospechoso(Exception):
    pass


def chequeo_semantico(res, pregunta):
    """Reglas baratas sobre la FORMA del resultado (no necesita gold)."""
    op = detectar_operacion(pregunta)
    agrupa = bool(re.search(r"\b(por|segun)\b", normalizar(pregunta)))
    v = _vec(res)
    if len(v) == 0 or np.isnan(v).any() or np.isinf(v).any():
        raise ResultadoSospechoso("el resultado tiene NaN/inf o está vacío: aplica dropna() a las variables y al ponderador")
    if op == "frecuencia" and len(v) < 2:
        raise ResultadoSospechoso("una distribución debe devolver una Serie con una fila por categoría (groupby + suma del ponderador)")
    if op == "promedio" and agrupa and len(v) < 2:
        raise ResultadoSospechoso("la pregunta pide agrupar: usa groupby sobre la variable de agrupación")


def consultar_v4(pregunta, cfg, generador=None):
    """Misma interfaz de salida que consultar() del Sprint 3."""
    t0 = time.perf_counter()
    if cfg.rag:
        rec = S.RET.buscar(pregunta, k=cfg.k)
    else:
        rec = S.DIC[S.DIC.en_df][["variable", "modulo", "etiqueta", "en_df"]].assign(score=0.0).reset_index(drop=True)
    reg = {"estado": "error", "codigo": None, "error": None, "reintentos": 0, "_resultado_obj": None,
           "recuperadas": rec[["variable", "modulo", "score"]].to_dict("records")}
    t_ret = time.perf_counter() - t0
    if cfg.solo_en_df and cfg.rag:
        if rec.empty or not rec.iloc[0].en_df:                       # abstención determinística (sin LLM)
            reg.update(estado="no_identificada", codigo="NO_IDENTIFICADA")
            reg["tiempos"] = {"retrieval": t_ret, "total": time.perf_counter() - t0}
            return reg
        rec = rec[rec.en_df].reset_index(drop=True)                   # el LLM solo ve variables cargadas
    gen = generador or (lambda q, r, e: generar_v4(q, r, e, cfg))
    error_previo, intentos = None, 0
    for intento in range(cfg.max_reintentos + 1):
        intentos = intento
        try:
            cod = gen(pregunta, rec, error_previo)
            reg["codigo"] = cod
            if cod.strip() == "NO_IDENTIFICADA":
                reg["estado"] = "no_identificada"; break
            res = ejecutar_seguro(cod)
            if cfg.postcheck:
                chequeo_semantico(res, pregunta)
            reg.update(estado="ok", _resultado_obj=res, error=None); break
        except Exception as e:
            error_previo = f"{type(e).__name__}: {e}"
            reg["error"] = error_previo
    reg["reintentos"] = intentos
    if reg["estado"] == "error" and cfg.solo_en_df and "Columna inexistente" in (reg["error"] or ""):
        reg["estado"] = "no_identificada"                             # la columna pedida no existe → abstenerse
    reg["tiempos"] = {"retrieval": t_ret, "total": time.perf_counter() - t0}
    return reg
