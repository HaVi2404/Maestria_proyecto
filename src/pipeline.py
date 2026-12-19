"""Pipeline del Sprint 3: recuperar, generar, validar, ejecutar, responder y registrar (log JSONL)."""
import json, re, time, uuid
from datetime import datetime
import pandas as pd
from src import estado as S
from src.config import ANIO, MAX_REINTENTOS, MODELO, MODULO, PESO, PROMPT_VERSION, RUTA_LOG
from src.generador import generar_codigo, modo_llm
from src.validador import ejecutar_seguro


def etiquetar_indice(res):
    """Cambia códigos por etiquetas de valor en el índice de Series."""
    if not isinstance(res, pd.Series): return res
    res = res.copy()
    if isinstance(res.index, pd.MultiIndex):
        niveles = [[S.VLABELS.get(n, {}).get(x, x) for x in res.index.get_level_values(i)] for i, n in enumerate(res.index.names)]
        res.index = pd.MultiIndex.from_arrays(niveles, names=res.index.names)
    else:
        res.index = [S.VLABELS.get(res.index.name, {}).get(x, x) for x in res.index]
    return res


def variables_usadas(codigo):
    return sorted({c for c in re.findall(r"\['([A-Z0-9_]+)'\]", codigo) if c in S.df.columns and c != PESO})


def formatear_resultado(res):
    r = etiquetar_indice(res)
    if isinstance(r, pd.Series):
        return r.to_string()
    if isinstance(r, dict):
        return "\n".join(f"{k}: {v:,.2f}" if isinstance(v, float) else f"{k}: {v:,}" for k, v in r.items())
    return f"{r:,.3f}" if isinstance(r, float) else str(r)


def construir_respuesta(pregunta, codigo, resultado, vars_):
    fuentes = "\n".join(f"  - {v}: {S.ETIQUETAS.get(v, '')} (módulo {MODULO}, ENAHO {ANIO})" for v in vars_)
    return (f"Resultado (cifras ponderadas con {PESO}, expandidas a población):\n{formatear_resultado(resultado)}\n\n"
            f"Variable(s) fuente:\n{fuentes or '  - (solo el factor de expansión)'}\n\n"
            f"Código ejecutado:\n{codigo}")


def registrar(reg):
    with open(RUTA_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(reg, ensure_ascii=False, default=str) + "\n")


def consultar(pregunta, k=8, generador=None, verbose=True, log=True):
    gen = generador or generar_codigo
    reg = {"id": uuid.uuid4().hex[:8], "timestamp": datetime.now().isoformat(timespec="seconds"),
           "pregunta": pregunta, "modo_datos": S.MODO_DATOS.split(" ")[0], "modo_llm": modo_llm(), "modelo": MODELO,
           "prompt_version": PROMPT_VERSION, "ponderador": PESO, "tiempos": {}, "intentos": [],
           "estado": "error", "codigo": None, "resultado": None, "respuesta": None, "error": None}
    t0 = time.perf_counter()
    rec = S.RET.buscar(pregunta, k=k)
    reg["tiempos"]["retrieval"] = time.perf_counter() - t0
    reg["recuperadas"] = rec[["variable", "modulo", "score"]].to_dict("records")

    error_previo, resultado, codigo = None, None, None
    t_gen = t_ej = 0.0
    for intento in range(MAX_REINTENTOS + 1):
        t1 = time.perf_counter()
        codigo = gen(pregunta, rec, error_previo)
        t_gen += time.perf_counter() - t1
        if codigo.strip() == "NO_IDENTIFICADA":
            reg["intentos"].append({"n": intento, "codigo": codigo, "error": None})
            reg["estado"] = "no_identificada"; break
        t2 = time.perf_counter()
        try:
            resultado = ejecutar_seguro(codigo)
            reg["intentos"].append({"n": intento, "codigo": codigo, "error": None})
            reg["estado"] = "ok"; t_ej += time.perf_counter() - t2; break
        except Exception as e:
            t_ej += time.perf_counter() - t2
            error_previo = f"{type(e).__name__}: {e}"
            reg["intentos"].append({"n": intento, "codigo": codigo, "error": error_previo})
            reg["error"] = error_previo
    reg["tiempos"]["generacion"], reg["tiempos"]["ejecucion"] = t_gen, t_ej
    reg["codigo"] = codigo
    print(codigo)
    reg["reintentos"] = max(len(reg["intentos"]) - 1, 0)

    t3 = time.perf_counter()
    if reg["estado"] == "ok":
        reg["error"] = None
        reg["variables_fuente"] = variables_usadas(codigo)
        reg["resultado"] = ({" | ".join(map(str, k)) if isinstance(k, tuple) else str(k): float(v)
                             for k, v in etiquetar_indice(resultado).items()}
                            if isinstance(resultado, pd.Series) else resultado)
        reg["respuesta"] = construir_respuesta(pregunta, codigo, resultado, reg["variables_fuente"])
    elif reg["estado"] == "no_identificada":
        reg["respuesta"] = ("No puedo calcular esta cifra con los datos cargados. Variables más cercanas: "
                            + ", ".join(f"{r['variable']} (módulo {r['modulo']})" for r in reg["recuperadas"][:3]))
    else:
        reg["respuesta"] = f"No se pudo ejecutar un código válido tras {MAX_REINTENTOS + 1} intentos. Último error: {reg['error']}"
    reg["tiempos"]["respuesta"] = time.perf_counter() - t3
    reg["tiempos"]["total"] = time.perf_counter() - t0
    reg["_resultado_obj"] = resultado
    if log:
        registrar({k: v for k, v in reg.items() if k != "_resultado_obj"})
    if verbose:
        print("=" * 90); print("PREGUNTA:", pregunta)
        print("Recuperadas:", ", ".join(f"{r['variable']}({r['score']})" for r in reg["recuperadas"][:5]))
        print(f"Estado: {reg['estado']} | reintentos: {reg['reintentos']} | total: {reg['tiempos']['total']*1000:.0f} ms\n")
        print(reg["respuesta"])
    return reg


def reiniciar_log():
    """Borra el log JSONL para una corrida limpia."""
    if RUTA_LOG.exists():
        RUTA_LOG.unlink()
