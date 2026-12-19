"""Slicing: métrica + IC + n, slices problemáticos, causas por slice, Δ antes/después y estabilidad."""
from dataclasses import replace
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.config import MIN_N
from src.estadistica import wilson
from src.runner import correr_benchmark

plt.style.use("dark_background")            # fondo oscuro para cuidar la vista


SLICE_COLS = ["intencion", "tipo_var", "var_con_nan", "req_group", "req_filtro", "rank_gold", "parafrasis"]


def tabla_slices(R, por, metrica="acierto", min_n=MIN_N):
    filas = []
    for val, g in R.groupby(por, dropna=False):
        n, k = len(g), int(g[metrica].astype(float).sum()); lo, hi = wilson(k, n)
        filas.append({"slice": f"{por}={val}", "n": n, "k": k, metrica: round(k / n, 3),
                      "IC95_lo": round(lo, 3), "IC95_hi": round(hi, 3), "n_suficiente": n >= min_n})
    return pd.DataFrame(filas)


def slices_problematicos(R, cols=SLICE_COLS, metrica="acierto", min_n=MIN_N):
    """Slices cuyo IC95 superior queda por DEBAJO de la métrica global (brecha significativa) y con n >= min_n."""
    glob = R[metrica].astype(float).mean()
    T = pd.concat([tabla_slices(R, c, metrica, min_n) for c in cols], ignore_index=True)
    T["brecha_vs_global"] = (T[metrica] - glob).round(3)
    T["problematico"] = (T.IC95_hi < glob) & T.n_suficiente
    return T.sort_values(["problematico", "brecha_vs_global"], ascending=[False, True]).reset_index(drop=True), glob


def causas_por_slice(R, por="intencion"):
    """Qué tipo de error domina en cada slice (solo filas con fallo)."""
    F = R[R.causa != "OK"]
    return pd.crosstab(F[por], F["causa"]).assign(total=lambda x: x.sum(axis=1))


def plot_slices(T, titulo="Exactitud por slice (IC95 Wilson)"):
    T = T[T.n > 0].sort_values("acierto")
    y = np.arange(len(T)); met = T.columns[T.columns.get_loc("k") + 1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(T) + 1.5))
    col = ["#ff6b6b" if not ok else "#4dd0e1" for ok in T.n_suficiente]       # rojo = n insuficiente
    ax.errorbar(T[met], y, xerr=[T[met] - T.IC95_lo, T.IC95_hi - T[met]], fmt="none", ecolor="#bbbbbb", capsize=3)
    ax.scatter(T[met], y, c=col, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([f"{s} (n={n})" for s, n in zip(T.slice, T.n)], fontsize=8)
    ax.set_xlim(0, 1.02); ax.set_title(titulo + "  ·  rojo: n < mínimo", fontsize=10); ax.grid(alpha=.2)
    plt.tight_layout(); plt.show()


def comparar(Rb, Rm, metrica="acierto", por=None, B=2000, seed=0):
    """Δ = mitigación − baseline, pareado por pregunta; IC95 por bootstrap sobre PLANTILLAS (las paráfrasis están correlacionadas)."""
    M = Rb[["id", "grupo", "intencion", metrica]].merge(Rm[["id", metrica]], on="id", suffixes=("_b", "_m"))
    M["d"] = M[metrica + "_m"].astype(float) - M[metrica + "_b"].astype(float)
    r = np.random.default_rng(seed)

    def fila(nombre, g):
        gs = g.groupby("grupo").d.agg(["sum", "count"])
        bs = [(lambda idx: gs["sum"].values[idx].sum() / gs["count"].values[idx].sum())(r.integers(0, len(gs), len(gs))) for _ in range(B)]
        lo, hi = np.quantile(bs, [.025, .975])
        return {"slice": nombre, "n": len(g), "baseline": round(g[metrica + "_b"].astype(float).mean(), 3),
                "mitigación": round(g[metrica + "_m"].astype(float).mean(), 3), "Δ": round(g.d.mean(), 3),
                "IC95_Δ": f"[{lo:+.2f}, {hi:+.2f}]"}
    filas = [fila("GLOBAL", M)] + [fila(f"{por or 'intencion'}={v}", g) for v, g in M.groupby(por or "intencion")]
    return pd.DataFrame(filas)


def estabilidad(B, cfg, semillas=(1, 2, 3, 4, 5), split="test", temperature=0.3):
    """Repite la corrida con distintas semillas (temperature>0): media ± desviación de la exactitud."""
    c = replace(cfg, temperature=temperature)
    vals = [correr_benchmark(B, c, split=split, semilla=s).acierto.astype(float).mean() for s in semillas]
    return pd.Series({"media": np.mean(vals), "desv_est": np.std(vals, ddof=1), "min": min(vals), "max": max(vals)}).round(3)
