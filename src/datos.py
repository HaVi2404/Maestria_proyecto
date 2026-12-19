"""Carga de la ENAHO y construcción del diccionario de variables (base del RAG)."""
import pandas as pd
from src.config import MODULO


def cargar_real(ruta):
    """Lee el .sav y devuelve (df, etiquetas de variable, etiquetas de valor)."""
    import pyreadstat
    df, meta = pyreadstat.read_sav(str(ruta))
    df.columns = df.columns.str.upper()
    etiquetas = {c.upper(): (meta.column_names_to_labels.get(c) or "") for c in meta.column_names}
    vlabels = {c.upper(): v for c, v in (meta.variable_value_labels or {}).items()}
    return df, etiquetas, vlabels


EXTRA = [
    ("03", "P300A", "¿Cuál es el idioma o lengua materna que aprendió en su niñez?", {1.: "Quechua", 2.: "Aimara", 3.: "Castellano"}),
    ("03", "P301A", "¿Cuál es el último año o grado de estudios que aprobó?", {1.: "Sin nivel", 4.: "Primaria completa", 6.: "Secundaria completa", 10.: "Superior universitaria completa"}),
    ("05", "OCU500", "Condición de actividad", {1.: "Ocupado", 2.: "Desocupado", 3.: "No PEA"}),
    ("05", "P507", "En su ocupación principal usted trabaja como", {1.: "Empleador", 2.: "Independiente", 3.: "Empleado", 4.: "Obrero"}),
    ("05", "P513T", "Total de horas trabajadas en la semana en la ocupación principal", {}),
    ("05", "I524A1", "Ingreso por trabajo dependiente en la ocupación principal (soles)", {}),
]


SINONIMOS = {
    "P203": "parentesco relacion jefe jefa hogar hijo hijos esposo conyuge nieto familia",
    "P204": "residente habitual vive reside",
    "P205": "ausente ausencia fuera del hogar",
    "P206": "presente presencia estuvo en el hogar",
    "P207": "sexo genero hombre mujer varon",
    "P208A": "edad años cumplidos antiguedad de vida",
    "P209": "estado civil conyugal casado soltero conviviente viudo divorciado",
    "DOMINIO": "region geografica costa sierra selva lima ambito",
    "ESTRATO": "tamaño poblacion habitantes urbano rural",
    "FACTOR07": "factor expansion ponderador peso",
    "P300A": "lengua idioma materna quechua castellano",
    "P301A": "educacion nivel educativo estudios grado instruccion escolaridad",
    "OCU500": "empleo trabajo ocupado desempleo actividad pea",
    "P507": "categoria ocupacional independiente empleado obrero",
    "P513T": "horas trabajadas jornada laboral semana",
    "I524A1": "ingreso sueldo salario remuneracion trabajo dependiente soles",
}


def construir_diccionario(df, etiquetas, vlabels):
    filas = []
    for v in df.columns:
        filas.append(dict(variable=v, modulo=MODULO, etiqueta=etiquetas.get(v, ""),
                          categorias=vlabels.get(v, {}), en_df=True,
                          numerica=pd.api.types.is_numeric_dtype(df[v])))
    for mod, v, et, vl in EXTRA:
        filas.append(dict(variable=v, modulo=mod, etiqueta=et, categorias=vl, en_df=False, numerica=True))
    d = pd.DataFrame(filas)
    d["categorias_txt"] = d["categorias"].apply(lambda x: "; ".join(str(t) for t in x.values()))
    d["sinonimos"] = d["variable"].map(SINONIMOS).fillna("")
    d["doc"] = d.apply(lambda r: f"{r.variable} {r.etiqueta} {r.categorias_txt} {r.sinonimos}", axis=1)
    return d
