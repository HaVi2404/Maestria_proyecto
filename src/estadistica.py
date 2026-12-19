"""Intervalos de confianza (Wilson, bootstrap) y utilidades numéricas."""
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    """IC 95 % de Wilson para una proporción (sirve con n pequeño)."""
    if n == 0:
        return (np.nan, np.nan)
    p, d = k / n, 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def boot_ci(x, f=np.mean, B=2000, seed=0, alpha=0.05):
    """IC por bootstrap percentil (latencias, métricas continuas)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    s = [f(r.choice(x, len(x))) for _ in range(B)]
    return tuple(np.quantile(s, [alpha / 2, 1 - alpha / 2]))


def _vec(x):
    """Aplana un resultado (escalar, dict, Series, DataFrame) a un vector float."""
    if isinstance(x, dict):
        v = list(x.values())
    elif isinstance(x, (pd.Series, pd.DataFrame)):
        v = np.asarray(x, float).ravel().tolist()
    else:
        v = [x]
    return np.array([float(i) for i in v], float)
