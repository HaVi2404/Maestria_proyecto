"""Taxonomía de causas de error y mitigación sugerida (clasificación automática)."""
import re
from src.config import PESO


MITIGACION = {
    "RESULTADO_NAN":            "Post-chequeo: rechazar NaN/inf y reintentar con feedback; mostrar % de vacíos de cada variable en el prompt.",
    "SIN_PONDERAR":             "Plan JSON + plantillas de código (el factor de expansión lo pone la plantilla, no el LLM) o post-chequeo del código.",
    "PROMEDIO_SOBRE_CATEGORICA":"Indicar el TIPO de variable en el contexto (categórica codificada ≠ numérica) + few-shot de distribución.",
    "SIN_AGRUPACION":           "Detector de intención ('por/según' → groupby) + few-shot de agrupación; post-chequeo de forma (Serie vs escalar).",
    "SIN_FILTRO":               "Few-shot de filtro por categoría; mostrar categorías con su código en el contexto.",
    "SEMANTICA_OTRA":           "Revisar manualmente; candidato a nueva categoría de la taxonomía.",
    "VALIDADOR_BLOQUEA":        "Ampliar lista blanca (p. ej. .apply sin lambda) o forzar patrones permitidos con few-shot / plan JSON.",
    "COLUMNA_INEXISTENTE":      "Filtro por metadatos (en_df) + abstención determinística cuando la variable no está cargada.",
    "ABSTENCION_FALLIDA":       "Abstención por regla: si la variable top-1 no está en el df → NO_IDENTIFICADA sin llamar al LLM.",
    "SOBREABSTENCION":          "Relajar la regla de abstención (usar umbral de score o variable más probable en el df).",
    "GOLD_INVALIDO":            "Corregir el evaluador: gold con dropna / comparación tolerante.",
    "OK":                       "—",
}


def clasificar_causa(f):
    """f: dict con estado, veredicto, esperaba_abst, intencion, codigo, error."""
    est, ver, cod = f["estado"], f.get("veredicto"), f.get("codigo") or ""
    err = f.get("error") or ""
    if f["esperaba_abst"]:
        return "OK" if est == "no_identificada" else "ABSTENCION_FALLIDA"
    if est == "no_identificada":
        return "SOBREABSTENCION"
    if est == "error":
        if "Columna inexistente" in err: return "COLUMNA_INEXISTENTE"
        if "CodigoNoPermitido" in err:   return "VALIDADOR_BLOQUEA"
        return "SEMANTICA_OTRA"
    if ver == "exacto":
        return "OK"
    if ver == "gold_invalido": return "GOLD_INVALIDO"
    if ver == "nan":           return "RESULTADO_NAN"
    if ver == "sin_ponderar" or PESO not in cod:
        return "SIN_PONDERAR"
    it = f["intencion"]
    if it in ("distribucion", "cruce") and re.search(r"np\.average|\.mean\(", cod):
        return "PROMEDIO_SOBRE_CATEGORICA"
    if it in ("promedio_por", "cruce") and not re.search(r"groupby|crosstab", cod):
        return "SIN_AGRUPACION"
    if it in ("filtro_promedio", "conteo") and not re.search(r"==|isin|between", cod):
        return "SIN_FILTRO"
    return "SEMANTICA_OTRA"
