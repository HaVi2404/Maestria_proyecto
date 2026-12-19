"""Runner: benchmark × configuración → tabla por pregunta, y resumen con IC."""
import contextlib, io
from dataclasses import replace
import numpy as np
import pandas as pd
from src.causas import clasificar_causa
from src.estadistica import boot_ci, wilson
from src.evaluador import veredicto
from src.pipeline_v4 import consultar_v4


def correr_benchmark(B, cfg, split=None, generador=None, semilla=None):
    cfg = replace(cfg, seed=semilla) if semilla is not None else cfg
    filas = []
    for it in B:
        if split and it["split"] != split:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            r = consultar_v4(it["pregunta"], cfg, generador)
        esperaba = it["gold"] is None
        if esperaba:
            ver = "abstuvo" if r["estado"] == "no_identificada" else "no_abstuvo"
        elif r["estado"] == "ok":
            ver = veredicto(r["_resultado_obj"], it["gold"], it["intencion"])
        else:
            ver = None
        vars_rec = [x["variable"] for x in r["recuperadas"]]
        rank = vars_rec.index(it["var_gold"]) + 1 if it["var_gold"] in vars_rec else None
        f = dict(config=cfg.nombre, id=it["id"], grupo=it["grupo"], split=it["split"], intencion=it["intencion"],
                 tipo_var=it["tipo_var"], var_con_nan=it["var_con_nan"], req_filtro=it["req_filtro"],
                 req_group=it["req_group"], parafrasis=it["parafrasis"], pregunta=it["pregunta"],
                 estado=r["estado"], veredicto=ver, esperaba_abst=esperaba, codigo=r["codigo"], error=r["error"],
                 reintentos=r["reintentos"], t_total_ms=r["tiempos"]["total"] * 1000,
                 rank_gold=("top1" if rank == 1 else "top2-5" if rank and rank <= 5 else "fuera_top5") if it["var_gold"] and cfg.rag else "n/a")
        f["ejecuto"] = (r["estado"] == "ok") if not esperaba else np.nan
        f["exacto"] = (ver == "exacto") if not esperaba else np.nan
        f["exacto_lax"] = (ver in ("exacto", "sin_ponderar")) if not esperaba else np.nan
        f["acierto"] = bool(ver == "exacto") if not esperaba else bool(ver == "abstuvo")   # métrica unificada
        f["silencioso"] = bool(r["estado"] == "ok" and ver not in ("exacto", "sin_ponderar")) if not esperaba else np.nan
        f["causa"] = clasificar_causa(f)
        filas.append(f)
    return pd.DataFrame(filas)


def resumen(R):
    """Métricas globales con IC 95 % (Wilson para proporciones, bootstrap para latencia)."""
    out = {}
    resp, oos = R[~R.esperaba_abst], R[R.esperaba_abst]
    for nombre, serie in (("ejecución sin error", resp.ejecuto), ("exactitud numérica", resp.exacto),
                          ("exactitud (lax: acepta sin ponderar)", resp.exacto_lax), ("abstención correcta", oos.acierto),
                          ("errores silenciosos / ejecutadas", resp[resp.ejecuto == True].silencioso)):
        s = serie.dropna().astype(float); n = len(s); k = int(s.sum())
        lo, hi = wilson(k, n)
        out[nombre] = f"{(k / n if n else np.nan):.2f}  [{lo:.2f}, {hi:.2f}]  n={n}"
    lo, hi = boot_ci(R.t_total_ms, np.median)
    out["latencia mediana ms"] = f"{R.t_total_ms.median():.0f}  [{lo:.0f}, {hi:.0f}]"
    out["reintentos promedio"] = f"{R.reintentos.mean():.2f}"
    return pd.Series(out).to_frame("valor")
