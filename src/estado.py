"""Estado compartido: datos cargados y objetos derivados. Se llena con inicializar()."""



df = None            # DataFrame del módulo 200
ETIQUETAS = {}       # variable -> etiqueta
VLABELS = {}         # variable -> {código: etiqueta de valor}
DIC = None           # diccionario del RAG
RET = None           # retriever híbrido
MODO_DATOS = "SIN DATOS"


def inicializar(df_, etiquetas, vlabels, modo_datos="REAL (ENAHO 2024, módulo 200)"):
    """Registra los datos y construye el diccionario y el retriever. Llamar una vez tras cargar la base."""
    global df, ETIQUETAS, VLABELS, DIC, RET, MODO_DATOS
    from src.datos import construir_diccionario
    from src.retriever import RetrieverHibrido
    df, ETIQUETAS, VLABELS, MODO_DATOS = df_, etiquetas, vlabels, modo_datos
    DIC = construir_diccionario(df, ETIQUETAS, VLABELS)
    RET = RetrieverHibrido(DIC)
    return DIC, RET
