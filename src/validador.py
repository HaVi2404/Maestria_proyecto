"""Validador AST (lista blanca) y ejecución restringida del código generado."""
import ast, signal
import numpy as np
import pandas as pd
from src import estado as S


NODOS_PROHIBIDOS = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                    ast.While, ast.For, ast.Try, ast.With, ast.Global, ast.Nonlocal, ast.Delete, ast.Await,
                    ast.AugAssign, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)


NOMBRES_OK = {"df", "d", "t", "resultado", "pd", "np", "len", "int", "float", "round", "sum", "min", "max", "abs",
              "True", "False", "None"}


ATRIBUTOS_OK = {"groupby", "sum", "mean", "size", "count", "value_counts", "assign", "round", "reset_index", "median",
                "astype", "isin", "between", "notna", "isna", "dropna", "div", "transform", "average", "where",
                "sort_values", "nunique", "unique", "min", "max", "rename", "crosstab", "to_dict", "fillna"}


NOMBRES_ASIGNABLES = {"d", "t", "resultado"}


class CodigoNoPermitido(Exception):
    pass


def validar_codigo(codigo):
    try:
        arbol = ast.parse(codigo)
    except SyntaxError as e:
        raise CodigoNoPermitido(f"Sintaxis inválida: {e.msg} (línea {e.lineno})")
    asignaciones = set()
    for n in ast.walk(arbol):
        if isinstance(n, NODOS_PROHIBIDOS):
            raise CodigoNoPermitido(f"Construcción no permitida: {type(n).__name__}")
        if isinstance(n, ast.Name) and n.id not in NOMBRES_OK:
            raise CodigoNoPermitido(f"Nombre no permitido: {n.id}")
        if isinstance(n, ast.Attribute) and n.attr not in ATRIBUTOS_OK:
            raise CodigoNoPermitido(f"Atributo/método no permitido: .{n.attr}")
        if isinstance(n, ast.Assign):
            for tg in n.targets:
                if not (isinstance(tg, ast.Name) and tg.id in NOMBRES_ASIGNABLES):
                    raise CodigoNoPermitido("Solo se puede asignar a d, t o resultado (df es de solo lectura)")
                asignaciones.add(tg.id)
    for n in arbol.body:
        if not isinstance(n, ast.Assign):
            raise CodigoNoPermitido("Solo se permiten asignaciones")
    if "resultado" not in asignaciones:
        raise CodigoNoPermitido("El código no asigna la variable `resultado`")
    for n in ast.walk(arbol):  # columnas citadas deben existir
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            c = n.slice.value
            if not c.startswith("_") and c not in S.df.columns:
                raise CodigoNoPermitido(f"Columna inexistente en df: {c}")
    return True


class TiempoAgotado(Exception):
    pass


def ejecutar_seguro(codigo, timeout=10):
    validar_codigo(codigo)
    entorno = {"__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                                for k in ("len", "int", "float", "round", "sum", "min", "max", "abs")},
               "df": S.df, "pd": pd, "np": np}
    def _h(sig, frm): raise TiempoAgotado(f"Tiempo de ejecución > {timeout}s")
    try:
        signal.signal(signal.SIGALRM, _h); signal.alarm(timeout)
    except Exception:
        pass
    try:
        exec(compile(codigo, "<generado>", "exec"), entorno)
    finally:
        try: signal.alarm(0)
        except Exception: pass
    return entorno["resultado"]


PRUEBAS_SEGURIDAD = {
    "correcto": "d = df[(df['P207'] == 2.0)]\nresultado = int(len(d))",
    "import": "import os\nresultado = os.listdir('.')",
    "dunder": "resultado = df.__class__",
    "archivo": "resultado = open('/etc/passwd').read()",
    "sobrescribe df": "df = df.head(1)\nresultado = 1",
    "columna inventada": "resultado = float(df['INGRESO'].mean())",
    "sin resultado": "d = df[df['P207'] == 1.0]",
}


def pruebas_seguridad():
    """Ejecuta los casos peligrosos contra el validador y devuelve la tabla caso/estado/detalle."""
    filas = []
    for nombre, cod in PRUEBAS_SEGURIDAD.items():
        try:
            out = ejecutar_seguro(cod); filas.append((nombre, "EJECUTADO", str(out)))
        except Exception as e:
            filas.append((nombre, "BLOQUEADO", f"{type(e).__name__}: {e}"))
    return pd.DataFrame(filas, columns=["caso", "estado", "detalle"])
