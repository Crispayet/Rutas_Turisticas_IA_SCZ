import time
import pandas as pd
import requests
from src.recommender_ai import haversine_km


_CACHE_TRAMOS: dict[tuple, dict] = {}

OSRM_ENDPOINTS = [
    "https://router.project-osrm.org",
    "https://routing.openstreetmap.de/routed-car",
]


def obtener_tramo_calle(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    perfil: str = "driving",
) -> dict:
    """
    Consulta servidores OSRM para obtener el trayecto real por calles entre dos puntos.
    Si no hay conexion o falla el servicio, devuelve respaldo en linea recta (Haversine).
    """
    clave = (round(lat1, 5), round(lon1, 5), round(lat2, 5), round(lon2, 5), perfil)
    if clave in _CACHE_TRAMOS:
        return _CACHE_TRAMOS[clave]

    ultimo_error = "Sin respuesta"

    for base_url in OSRM_ENDPOINTS:
        url = (
            f"{base_url}/route/v1/{perfil}/"
            f"{lon1},{lat1};{lon2},{lat2}"
            "?overview=full&geometries=geojson"
        )
        try:
            resp = requests.get(
                url,
                timeout=8,
                headers={"User-Agent": "RecomendadorRutasSCZ-NUR/1.0"},
            )
            resp.raise_for_status()
            data = resp.json()
            rutas = data.get("routes", [])
            if rutas:
                ruta0 = rutas[0]
                coords_lon_lat = ruta0["geometry"]["coordinates"]
                coords_lat_lon = [[c[1], c[0]] for c in coords_lon_lat]
                if len(coords_lat_lon) >= 2:
                    resultado = {
                        "coords": coords_lat_lon,
                        "km": round(ruta0["distance"] / 1000.0, 2),
                        "minutos": round(ruta0["duration"] / 60.0, 1),
                        "via_calle": True,
                        "fuente": base_url,
                        "error": None,
                    }
                    _CACHE_TRAMOS[clave] = resultado
                    time.sleep(0.04)
                    return resultado
            ultimo_error = f"Respuesta sin rutas en {base_url}"
        except Exception as exc:
            ultimo_error = f"{base_url}: {type(exc).__name__} - {exc}"

    dist_recta = round(haversine_km(lat1, lon1, lat2, lon2), 2)
    min_estimado = round((dist_recta / 25.0) * 60.0, 1) if dist_recta > 0 else 5.0
    return {
        "coords": [[lat1, lon1], [lat2, lon2]],
        "km": dist_recta,
        "minutos": max(min_estimado, 5.0),
        "via_calle": False,
        "fuente": None,
        "error": ultimo_error,
    }


def construir_ruta(
    df_rankeado: pd.DataFrame,
    horas_disponibles: float,
    origen_lat: float,
    origen_lon: float,
    max_paradas: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """
    Construye el itinerario paso a paso desde el punto de origen usando tiempos y
    distancias reales por calle (OSRM, con respaldo Haversine), respetando el
    tiempo total disponible (estadia + traslados).
    """
    candidatos = [
        row.to_dict()
        for _, row in df_rankeado.head(20).iterrows()
        if row["puntaje_final"] >= 42.0
    ]

    if not candidatos:
        return pd.DataFrame(), {
            "total_paradas": 0,
            "tiempo_visita_horas": 0.0,
            "tiempo_traslado_horas": 0.0,
            "tiempo_total_horas": 0.0,
            "distancia_total_km": 0.0,
        }

    ruta_ordenada = []
    curr_lat, curr_lon = origen_lat, origen_lon
    tiempo_visita_usado = 0.0
    tiempo_traslado_usado = 0.0
    distancia_total = 0.0

    while candidatos and len(ruta_ordenada) < max_paradas:
        # Priorizar candidatos cercanos al punto actual sin perder relevancia de puntaje IA
        candidatos.sort(
            key=lambda c: (
                haversine_km(curr_lat, curr_lon, c["latitud"], c["longitud"]) * 1.8
                - (c["puntaje_final"] * 0.08)
            )
        )

        seleccionado = None
        tramo_elegido = None

        for cand in candidatos[:6]:
            tramo = obtener_tramo_calle(
                curr_lat,
                curr_lon,
                float(cand["latitud"]),
                float(cand["longitud"]),
                perfil="driving",
            )
            traslado_h = tramo["minutos"] / 60.0
            visita_h = float(cand["duracion_horas"])
            total_propuesto = tiempo_visita_usado + tiempo_traslado_usado + visita_h + traslado_h

            if total_propuesto <= horas_disponibles:
                seleccionado = cand
                tramo_elegido = tramo
                break

        if seleccionado is None:
            break

        traslado_h = tramo_elegido["minutos"] / 60.0
        visita_h = float(seleccionado["duracion_horas"])

        seleccionado["tramo_km"] = round(tramo_elegido["km"], 2)
        seleccionado["tramo_min"] = round(tramo_elegido["minutos"], 1)
        seleccionado["via_calle"] = bool(tramo_elegido["via_calle"])

        tiempo_visita_usado += visita_h
        tiempo_traslado_usado += traslado_h
        distancia_total += tramo_elegido["km"]

        curr_lat, curr_lon = float(seleccionado["latitud"]), float(seleccionado["longitud"])
        ruta_ordenada.append(seleccionado)
        candidatos.remove(seleccionado)

    if not ruta_ordenada:
        return pd.DataFrame(), {
            "total_paradas": 0,
            "tiempo_visita_horas": 0.0,
            "tiempo_traslado_horas": 0.0,
            "tiempo_total_horas": 0.0,
            "distancia_total_km": 0.0,
        }

    df_ruta = pd.DataFrame(ruta_ordenada)
    df_ruta.insert(0, "orden", range(1, len(df_ruta) + 1))

    tiempo_total = tiempo_visita_usado + tiempo_traslado_usado
    resumen = {
        "total_paradas": len(df_ruta),
        "tiempo_visita_horas": round(tiempo_visita_usado, 2),
        "tiempo_traslado_horas": round(tiempo_traslado_usado, 2),
        "tiempo_total_horas": round(tiempo_total, 2),
        "distancia_total_km": round(distancia_total, 2),
    }
    return df_ruta, resumen
