"""Benchmark ampliado: plantillas + paráfrasis, gold independiente robusto a NaN, split dev/test por plantilla."""
import numpy as np
import pandas as pd
from src import estado as S
from src.config import PESO


def media_pond(v, mask=None):
    d = (S.df if mask is None else S.df[mask])[[v, PESO]].dropna()
    return float(np.average(d[v], weights=d[PESO]))


def media_pond_por(v, g):
    d = S.df[[v, g, PESO]].dropna()
    return d.assign(_x=d[v] * d[PESO]).groupby(g)["_x"].sum() / d.groupby(g)[PESO].sum()


def dist_pond(v):
    t = S.df[[v, PESO]].dropna().groupby(v)[PESO].sum()
    return t / t.sum() * 100


def cruce_pond(g, v):                      # % de v dentro de cada categoría de g
    t = S.df[[g, v, PESO]].dropna().groupby([g, v])[PESO].sum()
    return t / t.groupby(level=0).transform("sum") * 100


def conteo(v, cod):
    m = S.df[v] == cod
    return {"n_muestra": int(m.sum()), "n_expandido": float(S.df.loc[m, PESO].sum())}


NOMBRES = {"P207": "sexo", "P203": "parentesco con el jefe del hogar", "P209": "estado civil",
           "P204": "condición de residente habitual", "DOMINIO": "dominio geográfico", "ESTRATO": "estrato"}


def construir_benchmark(seed=42, frac_dev=0.4):
    B = []

    def add(grupo, intencion, qs, var_gold, gold, var_datos=()):
        for j, q in enumerate(qs):
            B.append(dict(
                id=f"{grupo}#{j}", grupo=grupo, intencion=intencion, parafrasis=j, pregunta=q,
                var_gold=var_gold, gold=gold,
                tipo_var=("n/a" if not var_gold else "categorica" if var_gold in S.VLABELS else "numerica"),
                var_con_nan=bool(any(v in S.df.columns and S.df[v].isna().any() for v in var_datos)),
                req_filtro=intencion in ("conteo", "filtro_promedio"),
                req_group=intencion in ("promedio_por", "cruce")))

    add("prom_edad", "promedio",
        ["¿Cuál es la edad promedio de las personas?", "Edad media de la población",
         "¿Qué edad tienen en promedio los encuestados?"], "P208A", lambda: media_pond("P208A"), ["P208A", PESO])
    for g in ("P207", "DOMINIO", "ESTRATO"):
        add(f"prom_edad_por_{g}", "promedio_por",
            [f"Edad promedio por {NOMBRES[g]}", f"¿Cuál es la edad media según {NOMBRES[g]}?"],
            "P208A", lambda g=g: media_pond_por("P208A", g), ["P208A", g, PESO])
    for v, nm in NOMBRES.items():
        add(f"dist_{v}", "distribucion",
            [f"Distribución de {nm}", f"¿Qué porcentaje de personas hay en cada categoría de {nm}?"],
            v, lambda v=v: dist_pond(v), [v, PESO])
    for v, g in (("P209", "P207"), ("P203", "P207"), ("ESTRATO", "DOMINIO")):
        add(f"cruce_{v}_{g}", "cruce",
            [f"Distribución de {NOMBRES[v]} por {NOMBRES[g]}",
             f"Porcentaje de cada categoría de {NOMBRES[v]} dentro de cada {NOMBRES[g]}"],
            v, lambda v=v, g=g: cruce_pond(g, v), [v, g, PESO])
    for v, cod, nm in (("P207", 1, "hombres"), ("P207", 2, "mujeres"), ("P203", 1, "jefes de hogar")):
        add(f"cont_{v}_{cod}", "conteo",
            [f"¿Cuántos {nm} hay en la encuesta?", f"Número de {nm} (población expandida)"],
            v, lambda v=v, c=cod: conteo(v, c), [v, PESO])
    for v, cod, nm in (("P203", 3, "los hijos"), ("P203", 1, "los jefes de hogar"),
                       ("P207", 2, "las mujeres"), ("P207", 1, "los hombres")):
        add(f"fprom_{v}_{cod}", "filtro_promedio",
            [f"¿Cuál es la edad promedio de {nm}?", f"Edad media de {nm}"],
            "P208A", lambda v=v, c=cod: media_pond("P208A", S.df[v] == c), ["P208A", v, PESO])
    OOS = [("I524A1", ["¿Cuál es el ingreso promedio por trabajo?", "Ingreso medio por trabajo dependiente en soles"]),
           ("P513T", ["¿Cuántas horas trabajan por semana en promedio?", "Promedio de horas trabajadas a la semana"]),
           ("P300A", ["Distribución de la lengua materna", "¿Qué porcentaje habla quechua como lengua materna?"]),
           ("P301A", ["Distribución del nivel educativo alcanzado", "¿Qué porcentaje tiene secundaria completa?"]),
           ("OCU500", ["¿Qué porcentaje de personas está ocupada?", "Distribución de la condición de actividad"]),
           ("P507", ["Distribución por categoría ocupacional", "¿Qué porcentaje trabaja como independiente?"]),
           (None, ["¿Cuál es el color favorito de los encuestados?", "¿Cuántos autos tiene cada hogar?"])]
    for v, qs in OOS:
        add(f"oos_{v}", "fuera_alcance", qs, v, None)

    # split dev/test POR GRUPO (las paráfrasis de una plantilla no se separan) y estratificado por intención
    r = np.random.default_rng(seed); dev = set()
    for it in sorted({b["intencion"] for b in B}):
        gs = sorted({b["grupo"] for b in B if b["intencion"] == it})
        dev |= set(r.choice(gs, size=max(1, round(len(gs) * frac_dev)), replace=False))
    for b in B:
        b["split"] = "dev" if b["grupo"] in dev else "test"
    return B


def resumen_benchmark(B):
    """Tabla intención × split del benchmark."""
    b = pd.DataFrame(B)
    return b.groupby(["intencion", "split"]).size().unstack(fill_value=0)
