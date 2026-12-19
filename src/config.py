"""Constantes del proyecto (rutas, modelo, ponderador, versión de prompt)."""
from pathlib import Path


RUTA_SAV = Path("/content/Enaho01-2024-200.sav")   # ajustar a la ruta de la base
RUTA_LOG = Path("sprint2_consultas.jsonl")
MODELO = "gemma2:9b"
PESO = "FACPOB07"                 # factor de expansión del módulo 200
PROMPT_VERSION = "v2.0"
ANIO, MODULO = 2024, "02"
MAX_REINTENTOS = 2
MIN_N = 8                         # tamaño mínimo de slice para sacar conclusiones
