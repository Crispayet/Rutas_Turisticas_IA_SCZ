from pathlib import Path
import folium
import pandas as pd
from src.route_builder import obtener_tramo_calle


def generar_mapa_ruta(
    df_ruta: pd.DataFrame,
    origen_lat: float,
    origen_lon: float,
    output_html: str | Path = "outputs/ruta_generada.html",
) -> tuple[folium.Map, dict]:
    """
    Genera un mapa interactivo en verde intenso siguiendo las calles reales entre paradas
    y devuelve (mapa, diagnostico_vial).
    """
    mapa = folium.Map(location=[origen_lat, origen_lon], zoom_start=13, tiles="OpenStreetMap")

    folium.Marker(
        location=[origen_lat, origen_lon],
        popup="Punto de Partida",
        tooltip="Inicio de la ruta",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(mapa)

    curr_lat, curr_lon = origen_lat, origen_lon
    tramos_calle = 0
    tramos_rectos = 0
    km_calle_total = 0.0
    min_calle_total = 0.0
    errores = []

    for _, row in df_ruta.iterrows():
        lat, lon = float(row["latitud"]), float(row["longitud"])
        tramo = obtener_tramo_calle(curr_lat, curr_lon, lat, lon, perfil="driving")

        if tramo["via_calle"]:
            tramos_calle += 1
            km_calle_total += tramo["km"]
            min_calle_total += tramo["minutos"]
            tooltip_tramo = f"Tramo {row['orden']}: {tramo['km']} km (~{tramo['minutos']} min por calle)"
        else:
            tramos_rectos += 1
            km_calle_total += tramo["km"]
            min_calle_total += tramo["minutos"]
            tooltip_tramo = f"Tramo {row['orden']}: ~{tramo['km']} km (estimado linea recta)"
            if tramo["error"]:
                errores.append(tramo["error"])

        folium.PolyLine(
            tramo["coords"],
            color="#047857",
            weight=5,
            opacity=0.92,
            tooltip=tooltip_tramo,
        ).add_to(mapa)

        popup_html = f"""
        <b>{row['orden']}. {row['nombre']}</b><br>
        Categoria: {row['categoria'].capitalize()}<br>
        Visita: {row['duracion_horas']} h | Traslado: {row.get('tramo_min', tramo['minutos'])} min<br>
        Puntaje IA: {row['puntaje_final']}/100
        """
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"Parada {row['orden']}: {row['nombre']}",
            icon=folium.Icon(color="darkgreen", icon="map-marker", prefix="fa"),
        ).add_to(mapa)

        curr_lat, curr_lon = lat, lon

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mapa.save(str(out_path))

    diagnostico = {
        "tramos_calle": tramos_calle,
        "tramos_rectos": tramos_rectos,
        "km_calle_total": round(km_calle_total, 2),
        "min_calle_total": round(min_calle_total, 1),
        "errores": errores,
    }
    return mapa, diagnostico
