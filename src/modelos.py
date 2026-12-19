"""Pruebas con varios modelos de Ollama: corrida, tablas, slices por intención y costo-calidad."""
from dataclasses import replace
import matplotlib.pyplot as plt
import pandas as pd
from src.generador import calentar, descargar
from src.pipeline_v4 import CONFIGS
from src.runner import correr_benchmark, resumen
from src.slicing import comparar


MODELOS = ["gemma2:9b",          # referencia (Sprint 3 y 4)
           "qwen2.5-coder:7b",   # orientado a código
           "llama3.1:8b"]        # generalista


CONFIGS_M = ["C1_ref_sprint3", "C6_completa"]   # referencia del Sprint 3 vs. configuración completa del Sprint 4


REF = MODELOS[0]


RES_M = {}      # (modelo, config_base, split) -> DataFrame por pregunta


def tabla_modelos(split):
    filas = [{"modelo": m, "config": n, **resumen(R)["valor"].to_dict()} for (m, n, s), R in RES_M.items() if s == split]
    return pd.DataFrame(filas).set_index(["modelo", "config"])


def pivote_intencion(split, cfg_base="C6_completa", metrica="acierto"):
    d = {m: R.groupby("intencion")[metrica].mean().round(2) for (m, n, s), R in RES_M.items() if s == split and n == cfg_base}
    return pd.DataFrame(d)


def plot_pivote(P, titulo):
    fig, ax = plt.subplots(figsize=(1.6 * P.shape[1] + 3, 0.5 * P.shape[0] + 1.5))
    im = ax.imshow(P.values.astype(float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns, rotation=20, fontsize=8)
    ax.set_yticks(range(P.shape[0])); ax.set_yticklabels(P.index, fontsize=8)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            ax.text(j, i, f"{P.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_title(titulo, fontsize=10); plt.colorbar(im, ax=ax, fraction=.04); plt.tight_layout(); plt.show()


def plot_costo_calidad(split):
    fig, ax = plt.subplots(figsize=(7, 4)); mk = {"C1_ref_sprint3": "o", "C6_completa": "s"}
    for (m, n, s), R in RES_M.items():
        if s != split: continue
        ax.scatter(R.t_total_ms.median() / 1000, R.acierto.mean(), marker=mk.get(n, "^"), s=70)
        ax.annotate(f"{m}\n{n.split('_')[0]}", (R.t_total_ms.median() / 1000, R.acierto.mean()), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("latencia mediana por pregunta (s)"); ax.set_ylabel("exactitud (acierto)"); ax.set_ylim(0, 1.02)
    ax.set_title(f"Calidad vs. costo · {split}"); ax.grid(alpha=.2); plt.tight_layout(); plt.show()


def comparar_vs_ref(split, cfg_base="C6_completa", por="intencion"):
    out = {}
    for m in MODELOS[1:]:
        if (m, cfg_base, split) in RES_M and (REF, cfg_base, split) in RES_M:
            out[m] = comparar(RES_M[(REF, cfg_base, split)], RES_M[(m, cfg_base, split)], por=por)
    return out


def correr_modelos(bench, split, configs=None, modelos=None, semilla=None):
    """Corre cada modelo con cada configuración base; guarda en RES_M[(modelo, config, split)]."""
    configs, modelos = configs or CONFIGS_M, modelos or MODELOS
    for m in modelos:
        calentar(m)
        for n in configs:
            cfg = replace(CONFIGS[n], nombre=f"{n}@{m}", modelo=m)
            R = correr_benchmark(bench, cfg, split=split, semilla=semilla)
            R["modelo"], R["cfg_base"] = m, n
            RES_M[(m, n, split)] = R
            print(f"  {m:18s} {n:16s} {split}: acierto={R.acierto.mean():.2f}  mediana={R.t_total_ms.median():.0f} ms")
        descargar(m)
