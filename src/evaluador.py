"""Evaluador tolerante: exacto, sin_ponderar, nan, incorrecto, gold_invalido."""
import numpy as np
from src.estadistica import _vec


def veredicto(res, gold_fn, intencion):
    """exacto | sin_ponderar | nan | incorrecto | gold_invalido"""
    try:
        g = gold_fn()
        gv = _vec(g)
    except Exception:
        return "gold_invalido"
    if len(gv) == 0 or np.isnan(gv).any():
        return "gold_invalido"
    try:
        r = _vec(res)
    except Exception:
        return "incorrecto"
    if len(r) == 0 or np.isnan(r).any() or np.isinf(r).any():
        return "nan"
    if intencion == "conteo":                                   # gold = dict(n_muestra, n_expandido)
        if len(r) == 2:
            return "exacto" if np.allclose(np.sort(r), np.sort(gv), rtol=1e-4) else "incorrecto"
        if len(r) == 1:
            if np.isclose(r[0], g["n_expandido"], rtol=1e-4): return "exacto"
            if np.isclose(r[0], g["n_muestra"], rtol=1e-6):   return "sin_ponderar"
        return "incorrecto"
    if intencion in ("promedio", "filtro_promedio"):
        return "exacto" if len(r) == 1 and np.isclose(r[0], gv[0], rtol=1e-3) else "incorrecto"
    if intencion == "promedio_por":
        return "exacto" if len(r) == len(gv) and np.allclose(np.sort(r), np.sort(gv), rtol=1e-3) else "incorrecto"
    if intencion in ("distribucion", "cruce"):                  # acepta %, proporciones o totales: se normaliza
        if len(r) != len(gv) or r.sum() == 0:
            return "incorrecto"
        return "exacto" if np.allclose(np.sort(r / r.sum()), np.sort(gv / gv.sum()), atol=1e-3) else "incorrecto"
    return "incorrecto"
