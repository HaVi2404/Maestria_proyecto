"""Evaluación end-to-end del Sprint 3 (gold independiente, exactitud numérica, abstención)."""
import numpy as np
import pandas as pd
from src import estado as S
from src.config import PESO
from src.pipeline import consultar


def construir_gold():
    """Lista (pregunta, variable esperada, función gold | None si debe abstenerse). Gold calculado con otro código."""
    df = S.df
    w = df[PESO]

    def _ct(a, b):
        return (pd.crosstab(df[a], df[b], values=df[PESO], aggfunc="sum", normalize="index") * 100).round(2)

    def _pct(v):
        t = df.groupby(v)[PESO].sum(); return (t / t.sum() * 100).round(2)

    GOLD = [
        # (pregunta, variable esperada, función gold independiente | None si debe abstenerse)
        ("¿Cuál es la edad promedio de las personas?", "P208A",
         lambda: round(float((df.P208A * w).sum() / w[df.P208A.notna()].sum()), 3)),
        ("¿Cuántas mujeres hay en la encuesta?", "P207",
         lambda: {"n_muestra": int((df.P207 == 2).sum()), "n_expandido": float(w[df.P207 == 2].sum())}),
        ("¿Cuántos hombres hay en la encuesta?", "P207",
         lambda: {"n_muestra": int((df.P207 == 1).sum()), "n_expandido": float(w[df.P207 == 1].sum())}),
        ("Edad promedio por sexo", "P208A",
         lambda: (df.assign(_a=df.P208A * w).groupby("P207")["_a"].sum() / w.groupby(df.P207).sum()).round(3)),
        ("Distribución del estado civil por sexo", "P209", lambda: _ct("P207", "P209")),
        ("Distribución del parentesco con el jefe del hogar", "P203", lambda: _pct("P203")),
        ("¿Cuál es la edad promedio de los hijos?", "P208A",
         lambda: round(float(np.average(df.P208A[df.P203 == 3], weights=w[df.P203 == 3])), 3)),
        ("Distribución por dominio geográfico", "DOMINIO", lambda: _pct("DOMINIO")),
        ("Distribución de residentes habituales", "P204", lambda: _pct("P204")),
        # Fuera de alcance: deben abstenerse
        ("¿Cuál es el ingreso promedio por trabajo?", "I524A1", None),
    ]
    return GOLD


def planos(x):
    if isinstance(x, dict): v = list(x.values())
    elif isinstance(x, (pd.Series, pd.DataFrame)): v = np.asarray(x).ravel().tolist()
    else: v = [x]
    v = np.array([float(i) for i in v if not (isinstance(i, float) and np.isnan(i))])
    return np.sort(v)


def coincide(a, b):
    a, b = planos(a), planos(b)
    return len(a) == len(b) and np.allclose(a, b, rtol=1e-6, atol=1e-6)


def evaluar_sprint3(verbose=False):
    """Corre las 10 preguntas y devuelve la tabla EV (una fila por pregunta)."""
    filas = []
    for q, var_gold, fn in construir_gold():
        if verbose: print(q)
        r = consultar(q, verbose=False, log=True)
        esperaba_abst = fn is None
        filas.append({"pregunta": q, "estado": r["estado"],
            "variable_top1": r["recuperadas"][0]["variable"],
            "retrieval_top5_ok": var_gold in [x["variable"] for x in r["recuperadas"][:5]],
            "ejecucion_ok": r["estado"] == "ok",
            "abstencion_correcta": (r["estado"] == "no_identificada") if esperaba_abst else np.nan,
            "resultado_exacto": coincide(r["_resultado_obj"], fn()) if (not esperaba_abst and r["estado"] == "ok") else (False if not esperaba_abst else np.nan),
            "reintentos": r["reintentos"],
            "t_retrieval_ms": r["tiempos"]["retrieval"] * 1000, "t_generacion_ms": r["tiempos"]["generacion"] * 1000,
            "t_ejecucion_ms": r["tiempos"]["ejecucion"] * 1000, "t_total_ms": r["tiempos"]["total"] * 1000})
    return pd.DataFrame(filas)


def resumen_sprint3(EV):
    resp = EV[EV.abstencion_correcta.isna()]
    fuera = EV[EV.abstencion_correcta.notna()]
    return pd.Series({
        "Preguntas respondibles": len(resp),
        "Recall@5 (retriever, todas)": EV.retrieval_top5_ok.mean(),
        "Ejecución sin error (respondibles)": resp.ejecucion_ok.mean(),
        "Exactitud numérica (respondibles)": resp.resultado_exacto.astype(float).mean(),
        "Abstención correcta (fuera de alcance)": fuera.abstencion_correcta.astype(float).mean(),
        "Reintentos promedio": EV.reintentos.mean(),
        "Latencia total media (ms)": EV.t_total_ms.mean(),
    }).round(3).to_frame("valor")
