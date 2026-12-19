"""Slicing retrospectivo del Sprint 3 (n = 10, exploratorio)."""
import numpy as np
from src.config import MIN_N
from src.estadistica import wilson
from src.slicing import tabla_slices


INTENCION_S3 = {
    "¿Cuál es la edad promedio de las personas?": "promedio",
    "¿Cuántas mujeres hay en la encuesta?": "conteo",
    "¿Cuántos hombres hay en la encuesta?": "conteo",
    "Edad promedio por sexo": "promedio_por",
    "Distribución del estado civil por sexo": "cruce",
    "Distribución del parentesco con el jefe del hogar": "distribucion",
    "¿Cuál es la edad promedio de los hijos?": "filtro_promedio",
    "Distribución por dominio geográfico": "distribucion",
    "Distribución de residentes habituales": "distribucion",
    "¿Cuál es el ingreso promedio por trabajo?": "fuera_alcance",
}


def retro_sprint3(EV, mostrar=print):
    """Recibe la tabla EV del Sprint 3; imprime/muestra los slices por familia de intención y devuelve S3."""
    S3 = EV.copy()
    S3["intencion"] = S3.pregunta.map(INTENCION_S3)
    S3["acierto"] = np.where(S3.abstencion_correcta.notna(), S3.abstencion_correcta.astype(float) == 1, S3.resultado_exacto.astype(float) == 1)
    S3["ejecuto"] = S3.ejecucion_ok
    S3["familia"] = S3.intencion.replace({"distribucion": "distribucion/cruce", "cruce": "distribucion/cruce"})
    print("Global S3:", f"acierto {S3.acierto.sum()}/{len(S3)}  IC95 Wilson", tuple(round(x, 2) for x in wilson(int(S3.acierto.sum()), len(S3))))
    for c in ("acierto", "ejecuto"):
        print(f"\n== {c} por familia de intención ==")
        mostrar(tabla_slices(S3, "familia", c, min_n=MIN_N))
    return S3
