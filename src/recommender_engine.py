import math
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


class TouristRouteRecommender:
    """
    Sistema Recomendador Híbrido de Rutas Turísticas para Santa Cruz de la Sierra.
    Combina:
      1. Filtrado Basado en Contenido (TF-IDF + Similitud del Coseno).
      2. Filtrado Colaborativo (Factorización matricial SVD sobre ratings históricos).
      3. Clustering de Perfiles (K-Means) para segmentación de turistas.
      4. Modelo Contextual Ponderado (clima, presupuesto, horario y distancia Haversine).
      5. Optimización secuencial de ruta (Vecino Más Cercano / Greedy TSP con restricción de tiempo).
    """

    def __init__(self, places_path: str, ratings_path: str):
        self.places_df = pd.read_csv(places_path)
        self.ratings_df = pd.read_csv(ratings_path)
        self._prepare_content_model()
        self._prepare_collaborative_and_clustering()

    def _prepare_content_model(self):
        """Entrena vectorizador TF-IDF con categorías, subcategorías y etiquetas."""
        self.places_df["corpus"] = (
            self.places_df["categoria"].fillna("") + " " +
            self.places_df["subcategoria"].fillna("") + " " +
            self.places_df["tags"].fillna("")
        )
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.places_df["corpus"])

    def _prepare_collaborative_and_clustering(self):
        """Construye matriz Usuario-Ítem, aplica SVD (filtrado colaborativo) y K-Means (clustering)."""
        user_item = self.ratings_df.pivot_table(
            index="usuario_id", columns="lugar_id", values="rating", fill_value=0
        )
        # Asegurar columnas para todos los lugares
        for place_id in self.places_df["id"]:
            if place_id not in user_item.columns:
                user_item[place_id] = 0.0
        self.user_item_matrix = user_item[self.places_df["id"].tolist()]

        # SVD para predicción colaborativa latente
        n_components = min(4, self.user_item_matrix.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = self.svd.fit_transform(self.user_item_matrix)
        reconstructed = np.dot(user_factors, self.svd.components_)
        self.collab_scores_df = pd.DataFrame(
            reconstructed,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns,
        )

        # Clustering K-Means sobre perfiles históricos
        self.kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        self.user_clusters = self.kmeans.fit_predict(self.user_item_matrix)

    @staticmethod
    def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calcula distancia geodésica en kilómetros entre dos coordenadas."""
        r = 6371.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)
        a = (
            math.sin(dphi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
        )
        return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def detect_user_cluster(self, content_scores: np.ndarray) -> int:
        """Asigna al nuevo usuario al clúster de turistas más afín."""
        pseudo_profile = (content_scores * 5.0).reshape(1, -1)
        return int(self.kmeans.predict(pseudo_profile)[0])

    def recommend_route(
        self,
        interests_text: str,
        available_hours: float,
        max_budget_bs: float,
        weather: str = "soleado",
        start_hour: int = 9,
        start_coords: tuple = (-17.7833, -63.1821),  # Plaza 24 de Septiembre por defecto
        w_content: float = 0.45,
        w_collab: float = 0.25,
        w_quality: float = 0.15,
        w_proximity: float = 0.15,
    ) -> dict:
        """
        Genera una ruta personalizada optimizada según intereses y variables contextuales.
        """
        df = self.places_df.copy()

        # 1. Similitud de contenido (TF-IDF + Coseno)
        user_vec = self.vectorizer.transform([interests_text])
        content_sim = cosine_similarity(user_vec, self.tfidf_matrix).flatten()
        df["score_contenido"] = content_sim

        # 2. Puntaje colaborativo basado en usuarios del mismo clúster
        cluster_id = self.detect_user_cluster(content_sim)
        cluster_users = self.user_item_matrix.index[self.user_clusters == cluster_id]
        collab_raw = self.collab_scores_df.loc[cluster_users].mean(axis=0).values
        collab_norm = (
            (collab_raw - collab_raw.min()) / (collab_raw.max() - collab_raw.min() + 1e-9)
        )
        df["score_colaborativo"] = collab_norm

        # 3. Calidad base normalizada
        df["score_calidad"] = df["calificacion_base"] / 5.0

        # 4. Distancia inicial desde el punto de partida
        df["dist_inicio_km"] = df.apply(
            lambda row: self.haversine_km(
                start_coords[0], start_coords[1], row["latitud"], row["longitud"]
            ),
            axis=1,
        )
        df["score_proximidad"] = 1 / (1 + df["dist_inicio_km"] / 5.0)

        # 5. Filtrado contextual duro (Clima y Horario)
        if weather.lower() in ["lluvioso", "tormenta", "lluvia"]:
            df = df[df["apto_lluvia"] == 1].copy()

        end_hour_limit = start_hour + available_hours
        df = df[
            (df["horario_apertura"] <= end_hour_limit)
            & (df["horario_cierre"] >= start_hour + 1)
        ].copy()

        if df.empty:
            return {
                "cluster_id": cluster_id,
                "ruta": [],
                "tiempo_total_min": 0,
                "costo_total_bs": 0,
                "distancia_total_km": 0,
                "mensaje": "No se encontraron lugares compatibles con el clima u horario seleccionado.",
            }

        # 6. Puntaje Híbrido Ponderado
        df["puntaje_final"] = (
            w_content * df["score_contenido"]
            + w_collab * df["score_colaborativo"]
            + w_quality * df["score_calidad"]
            + w_proximity * df["score_proximidad"]
        )

        # 7. Construcción secuencial de la ruta (Greedy TSP con restricción de tiempo y presupuesto)
        candidates = df.sort_values(by="puntaje_final", ascending=False).to_dict("records")
        selected_route = []
        remaining_minutes = int(available_hours * 60)
        remaining_budget = float(max_budget_bs)
        current_lat, current_lon = start_coords
        total_distance_km = 0.0
        current_time_min = start_hour * 60

        while candidates and remaining_minutes > 0:
            best_idx = None
            best_step_utility = -1.0
            best_travel_min = 0
            best_dist = 0.0

            for idx, place in enumerate(candidates):
                if place["costo_bs"] > remaining_budget:
                    continue

                dist = self.haversine_km(
                    current_lat, current_lon, place["latitud"], place["longitud"]
                )
                # Velocidad promedio urbana en Santa Cruz: ~25 km/h + 5 min margen
                travel_min = int(round((dist / 25.0) * 60)) + 5
                total_needed = travel_min + int(place["duracion_min"])

                arrival_hour = (current_time_min + travel_min) / 60.0
                departure_hour = (current_time_min + total_needed) / 60.0

                if (
                    total_needed <= remaining_minutes
                    and arrival_hour >= place["horario_apertura"]
                    and departure_hour <= place["horario_cierre"]
                ):
                    # Penalizar levemente saltos muy largos respecto al punto actual
                    step_utility = place["puntaje_final"] / (1 + 0.08 * dist)
                    if step_utility > best_step_utility:
                        best_step_utility = step_utility
                        best_idx = idx
                        best_travel_min = travel_min
                        best_dist = dist

            if best_idx is None:
                break

            chosen = candidates.pop(best_idx)
            chosen["distancia_tramo_km"] = round(best_dist, 2)
            chosen["traslado_min"] = best_travel_min
            chosen["hora_llegada"] = f"{int((current_time_min + best_travel_min)//60):02d}:{int((current_time_min + best_travel_min)%60):02d}"
            current_time_min += best_travel_min + int(chosen["duracion_min"])
            chosen["hora_salida"] = f"{int(current_time_min//60):02d}:{int(current_time_min%60):02d}"

            selected_route.append(chosen)
            remaining_minutes -= best_travel_min + int(chosen["duracion_min"])
            remaining_budget -= float(chosen["costo_bs"])
            total_distance_km += best_dist
            current_lat, current_lon = chosen["latitud"], chosen["longitud"]

        return {
            "cluster_id": cluster_id,
            "ruta": selected_route,
            "tiempo_total_min": int(available_hours * 60) - remaining_minutes,
            "costo_total_bs": round(max_budget_bs - remaining_budget, 2),
            "distancia_total_km": round(total_distance_km, 2),
            "mensaje": "Ruta generada exitosamente." if selected_route else "Presupuesto o tiempo insuficiente para completar una visita.",
        }