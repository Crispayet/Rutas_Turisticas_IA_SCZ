import folium


def generate_route_map(route_data: dict, start_coords=(-17.7833, -63.1821), output_html="ruta_turistica_scz.html"):
    """
    Genera un mapa interactivo HTML en Santa Cruz de la Sierra con marcadores numerados y polilínea.
    """
    m = folium.Map(location=start_coords, zoom_start=13, tiles="OpenStreetMap")

    # Marcador de punto de partida
    folium.Marker(
        location=start_coords,
        popup="<b>Punto de Partida</b>",
        tooltip="Inicio del recorrido",
        icon=folium.Icon(color="black", icon="play", prefix="fa"),
    ).add_to(m)

    coordinates = [start_coords]
    ruta = route_data.get("ruta", [])

    for step, place in enumerate(ruta, start=1):
        coords = (place["latitud"], place["longitud"])
        coordinates.append(coords)

        popup_html = f"""
        <div style="font-family: Arial; width: 220px;">
            <h4 style="margin:0; color:#1b4332;">#{step} {place['nombre']}</h4>
            <p style="margin:4px 0;"><b>Categoría:</b> {place['categoria']} ({place['subcategoria']})</p>
            <p style="margin:4px 0;"><b>Horario:</b> {place['hora_llegada']} - {place['hora_salida']}</p>
            <p style="margin:4px 0;"><b>Costo est.:</b> {place['costo_bs']} Bs</p>
            <p style="margin:4px 0;"><b>Score IA:</b> {place['puntaje_final']:.2f}</p>
        </div>
        """

        folium.Marker(
            location=coords,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"Parada {step}: {place['nombre']}",
            icon=folium.Icon(color="green", icon="info-sign"),
        ).add_to(m)

    if len(coordinates) > 1:
        folium.PolyLine(
            locations=coordinates,
            color="#2d6a4f",
            weight=4,
            opacity=0.85,
            tooltip="Ruta Turística Recomendada",
        ).add_to(m)

    m.save(output_html)
    return output_html