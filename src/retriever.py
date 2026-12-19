"""Retriever híbrido (BM25 + TF-IDF de n-gramas + RRF) y su evaluación aislada."""
import math, re, unicodedata
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


STOP = set("""el la los las un una unos unas de del al y o en por para con sin que cual cuales cuanto cuantos cuantas
es son hay ha han se su sus lo le les a e u mas menos como donde este esta estos estas entre sobre segun""".split())


def normalizar(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9ñ]+", " ", t).strip()


def tokens(t):
    return [w for w in normalizar(t).split() if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avgdl = np.mean([len(d) for d in self.docs])
        df_ = {}
        for d in self.docs:
            for w in set(d):
                df_[w] = df_.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.N - n + .5) / (n + .5)) for w, n in df_.items()}

    def scores(self, q):
        out = np.zeros(self.N)
        for i, d in enumerate(self.docs):
            L = len(d)
            for w in tokens(q):
                f = d.count(w)
                if f:
                    out[i] += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avgdl))
        return out


class RetrieverHibrido:
    def __init__(self, dic, usar_sinonimos=True):
        self.dic = dic.reset_index(drop=True)
        docs = (self.dic["doc"] if usar_sinonimos else
                self.dic.apply(lambda r: f"{r.variable} {r.etiqueta} {r.categorias_txt}", axis=1)).map(normalizar)
        self.bm25 = BM25(docs.tolist())
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.M = self.tfidf.fit_transform(docs)

    def _rank(self, s):
        return np.argsort(-s, kind="stable")

    def buscar(self, q, k=5, metodo="hibrido", c=60):
        s_bm = self.bm25.scores(q)
        s_tf = cosine_similarity(self.tfidf.transform([normalizar(q)]), self.M).ravel()
        if metodo == "bm25":
            s, orden = s_bm, self._rank(s_bm)
        elif metodo == "tfidf":
            s, orden = s_tf, self._rank(s_tf)
        else:  # RRF
            s = np.zeros(len(self.dic))
            for sc in (s_bm, s_tf):
                for pos, idx in enumerate(self._rank(sc)):
                    if sc[idx] > 0:          # un documento sin coincidencia no aporta al ranking
                        s[idx] += 1 / (c + pos + 1)
            orden = self._rank(s)
        res = self.dic.iloc[orden[:k]][["variable", "modulo", "etiqueta", "en_df"]].copy()
        res["score"] = s[orden[:k]].round(4)
        return res.reset_index(drop=True)


EVAL_RET = [
    ("¿Cuál es la edad promedio de las personas?", "P208A"),
    ("¿Cuántas mujeres hay en la encuesta?", "P207"),
    ("¿Cuántos hombres viven en los hogares?", "P207"),
    ("Distribución del estado civil por sexo", "P209"),
    ("¿Qué porcentaje de personas está casada?", "P209"),
    ("Distribución del parentesco con el jefe del hogar", "P203"),
    ("¿Cuántos hijos hay en el hogar?", "P203"),
    ("Personas que son residentes habituales", "P204"),
    ("Miembros ausentes del hogar más de 30 días", "P205"),
    ("Personas presentes en el hogar por 30 días o más", "P206"),
    ("Distribución por dominio geográfico", "DOMINIO"),
    ("Población según estrato urbano o rural", "ESTRATO"),
    ("¿Cuál es el factor de expansión promedio?", "FACTOR07"),
    ("Años cumplidos de cada persona", "P208A"),
    ("¿Cuál es el ingreso promedio por trabajo?", "I524A1"),
    ("Distribución del nivel educativo alcanzado", "P301A"),
    ("¿Cuántas horas trabajan por semana?", "P513T"),
    ("¿Qué lengua materna aprendió en la niñez?", "P300A"),
]


def evaluar_retriever(ret, metodo, ks=(1, 3, 5)):
    rr, hits = [], {k: [] for k in ks}
    for q, gold in EVAL_RET:
        vars_ = ret.buscar(q, k=max(ks), metodo=metodo)["variable"].tolist()
        pos = vars_.index(gold) + 1 if gold in vars_ else None
        rr.append(1 / pos if pos else 0.0)
        for k in ks:
            hits[k].append(float(gold in vars_[:k]))
    return {**{f"Recall@{k}": np.mean(v) for k, v in hits.items()}, "MRR": np.mean(rr)}


def evaluar_retriever_completo(dic):
    """Métricas por método (bm25/tfidf/hibrido) con y sin sinónimos. Devuelve el DataFrame RES_RET."""
    filas = []
    for sin in (True, False):
        r = RetrieverHibrido(dic, usar_sinonimos=sin)
        for m in ("bm25", "tfidf", "hibrido"):
            filas.append({"sinonimos": sin, "metodo": m, **evaluar_retriever(r, m)})
    return pd.DataFrame(filas).round(3)


def plot_retriever(res_ret):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for a, sin in zip(ax, (True, False)):
        sub = res_ret[res_ret.sinonimos == sin].set_index("metodo")[["Recall@1", "Recall@3", "Recall@5", "MRR"]]
        sub.plot.bar(ax=a, rot=0, legend=(sin is True))
        a.set_title("Con sinónimos" if sin else "Sin sinónimos"); a.set_ylim(0, 1.05); a.set_xlabel("")
    plt.suptitle("Retriever: métricas por método (objetivo Sprint 2: Recall@5 ≥ 0.85)", y=1.02)
    plt.tight_layout(); plt.show()
