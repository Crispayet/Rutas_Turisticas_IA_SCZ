import math
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


SPANISH_STOPWORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
    "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
    "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
    "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos",
    "que", "unos", "yo", "otro", "otras", "otra", "el", "tanto", "esa", "estos",
    "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar", "estas",
    "algunas", "algo", "nosotros", "quiero", "quisiera", "busco", "gustaria", "ir",
    "ver", "hacer", "plan", "lugar", "lugares", "ruta", "santa", "cruz"
}


def normalizar_texto(texto: str) -> str:
    """Limpia tildes, signos y palabras vacias para procesamiento NLP."""
    texto = texto.lower().strip()
    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )
    tokens = re.findall(r"[a-z0-9_]+", texto)
    tokens_filtrados = [t for t in tokens if t not in SPANISH_STOPWORDS and len(t) > 2]
    return " ".join(tokens_filtrados) if tokens_filtrados else texto


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula distancia en kilometros entre dos coordenadas geograficas."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _hora_a_minutos(hora_str: str) -> int:
    h, m = map(int, hora_str.split(":"))
    return h * 60 + m


class RecomendadorTuristicoIA:
    def __init__(self, df_lugares: pd.DataFrame, df_intenciones: pd.DataFrame):
        self.df_lugares = df_lugares.copy()
        self.df_intenciones = df_intenciones.copy()

        # Corpus normalizado de cada lugar (nombre + categoria + etiquetas + descripcion + perfil)
        self.df_lugares["corpus_nlp"] = (
            self.df_lugares["nombre"]
            + " "
            + self.df_lugares["categoria"]
            + " "
            + self.df_lugares["etiquetas_texto"]
            + " "
            + self.df_lugares["descripcion"]
            + " "
            + self.df_lugares["perfil_ideal"]
        ).apply(normalizar_texto)

        # 1. Vectorizador TF-IDF compartido para analisis semantico de texto (NLP)
        self.df_intenciones["texto_limpio"] = self.df_intenciones["texto"].apply(normalizar_texto)
        corpus_total = pd.concat(
            [self.df_lugares["corpus_nlp"], self.df_intenciones["texto_limpio"]],
            ignore_index=True,
        )
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.vectorizer.fit(corpus_total)

        self.matriz_lugares = self.vectorizer.transform(self.df_lugares["corpus_nlp"])

        # 2. Clasificador supervisado (Regresion Logistica) para predecir perfil desde texto libre
        x_train = self.vectorizer.transform(self.df_intenciones["texto_limpio"])
        y_train = self.df_intenciones["perfil_objetivo"]
        self.clasificador_perfil = LogisticRegression(max_iter=500, random_state=42)
        self.clasificador_perfil.fit(x_train, y_train)

        # 3. Clustering no supervisado (KMeans) sobre los vectores TF-IDF de los lugares
        n_clusters = min(6, len(self.df_lugares))
        self.kmeans_lugares = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.df_lugares["cluster_tematico"] = self.kmeans_lugares.fit_predict(self.matriz_lugares)

    def analizar_mensaje_usuario(self, mensaje: str) -> dict:
        """Interpreta el mensaje libre del usuario con NLP + Clasificador + Clustering."""
        texto_limpio = normalizar_texto(mensaje)
        vec_usuario = self.vectorizer.transform([texto_limpio])

        perfil_predicho = str(self.clasificador_perfil.predict(vec_usuario)[0])
        probs = self.clasificador_perfil.predict_proba(vec_usuario)[0]
        confianza = round(float(np.max(probs)) * 100, 1)
        cluster_tematico = int(self.kmeans_lugares.predict(vec_usuario)[0])

        etiquetas_legibles = {
            "explorador_naturaleza": "Explorador de Naturaleza y Aire Libre",
            "cultural_urbano": "Turista Cultural e Historico",
            "gastronomico_social": "Ruta Gastronomica y Local",
            "familiar_relax": "Plan Urbano, Compras y Relax",
        }

        return {
            "texto_procesado": texto_limpio,
            "perfil_codigo": perfil_predicho,
            "perfil_nombre": etiquetas_legibles.get(perfil_predicho, perfil_predicho),
            "confianza_pct": confianza,
            "cluster_tematico": cluster_tematico,
            "vector_usuario": vec_usuario,
        }

    def calcular_puntajes(self, contexto: dict) -> tuple[pd.DataFrame, dict]:
        """Calcula puntajes combinando IA (NLP + Clasificacion + Clustering) y variables contextuales."""
        df = self.df_lugares.copy()
        mensaje = contexto["mensaje_usuario"]
        clima = contexto["clima"]
        horas_disp = contexto["horas_disponibles"]
        hora_inicio_min = _hora_a_minutos(contexto["hora_inicio"])
        origen_lat = contexto["origen_lat"]
        origen_lon = contexto["origen_lon"]

        analisis_ia = self.analizar_mensaje_usuario(mensaje)
        vec_usuario = analisis_ia["vector_usuario"]

        # A. Similitud semantica directa entre lo que escribio el usuario y cada lugar
        sim_nlp = cosine_similarity(vec_usuario, self.matriz_lugares).flatten()
        max_sim = float(np.max(sim_nlp)) if np.max(sim_nlp) > 0 else 1.0
        sim_nlp_norm = sim_nlp / max_sim

        # B. Coincidencia con el perfil clasificado por el modelo supervisado
        match_perfil = np.where(df["perfil_ideal"] == analisis_ia["perfil_codigo"], 1.0, 0.20)

        # C. Coincidencia con el cluster tematico KMeans
        match_cluster = np.where(df["cluster_tematico"] == analisis_ia["cluster_tematico"], 1.0, 0.30)

        score_ia = 0.50 * sim_nlp_norm + 0.30 * match_perfil + 0.20 * match_cluster

        # D. Variables contextuales: clima, horario, duracion, cercania y popularidad
        if clima in ("lluvioso", "calor_extremo"):
            score_clima = np.where(df["bajo_techo"] == 1, 1.0, 0.20)
        else:
            score_clima = np.where(df["bajo_techo"] == 0, 1.0, 0.80)

        score_tiempo = np.where(
            df["duracion_horas"] <= horas_disp,
            1.0 - (df["duracion_horas"] / max(horas_disp * 2.5, 1.0)),
            0.10,
        )

        abierto = []
        for _, row in df.iterrows():
            ap = _hora_a_minutos(row["horario_apertura"])
            ci = _hora_a_minutos(row["horario_cierre"])
            dur_min = int(row["duracion_horas"] * 60)
            esta_abierto = (hora_inicio_min >= ap) and (hora_inicio_min + dur_min <= ci)
            abierto.append(1.0 if esta_abierto else 0.15)
        score_horario = np.array(abierto)

        distancias = [
            haversine_km(origen_lat, origen_lon, row["latitud"], row["longitud"])
            for _, row in df.iterrows()
        ]
        df["distancia_origen_km"] = np.round(distancias, 2)
        max_dist = max(max(distancias), 1.0)
        score_cercania = 1.0 - (df["distancia_origen_km"] / (max_dist * 1.25))

        score_pop = df["popularidad"] / 5.0

        puntaje_total = (
            0.40 * score_ia
            + 0.18 * score_clima
            + 0.16 * score_horario
            + 0.10 * score_tiempo
            + 0.11 * score_cercania
            + 0.05 * score_pop
        ) * 100

        df["score_ia"] = np.round(score_ia * 100, 1)
        df["score_clima"] = np.round(score_clima * 100, 1)
        df["puntaje_final"] = np.round(puntaje_total, 1)

        return df.sort_values(by="puntaje_final", ascending=False).reset_index(drop=True), analisis_ia
