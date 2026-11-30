import os
import streamlit as st
import pandas as pd
from src.recommender_engine import TouristRouteRecommender
from src.map_visualizer import generate_route_map
import streamlit.components.v1 as components

st.set_page_config(page_title="Rutas Turísticas IA - Santa Cruz", page_icon="🌴", layout="wide")

base_dir = os.path.dirname(os.path.abspath(__file__))
recommender = TouristRouteRecommender(
    os.path.join(base_dir, "data", "lugares.csv"),
    os.path.join(base_dir, "data", "usuarios_ratings.csv"),
)

st.title("🌴 Sistema Recomendador de Rutas Turísticas Personalizadas con IA")
st.caption("Santa Cruz de la Sierra, Bolivia | Proyecto Semestral - Programación IV (Universidad NUR)")

with st.sidebar:
    st.header("Preferencias y Contexto")
    intereses = st.text_area(
        "Intereses turísticos",
        value="historia cultura comida tipica cafe",
        help="Escribe palabras clave como: naturaleza, arte, historia, comida tipica, compras, familia, aventura",
    )
    horas = st.slider("Tiempo disponible (horas)", min_value=1.0, max_value=12.0, value=5.0, step=0.5)
    presupuesto = st.number_input("Presupuesto máximo (Bs)", min_value=0, max_value=2000, value=200, step=20)
    clima = st.selectbox("Condición climática actual", ["soleado", "nublado", "lluvioso"])
    hora_inicio = st.slider("Hora de inicio", min_value=6, max_value=20, value=9)
    generar = st.button("Generar Ruta Óptima", type="primary", use_container_width=True)

if generar:
    res = recommender.recommend_route(
        interests_text=intereses,
        available_hours=horas,
        max_budget_bs=presupuesto,
        weather=clima,
        start_hour=hora_inicio,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Paradas Sugeridas", len(res["ruta"]))
    col2.metric("Tiempo Total", f"{res['tiempo_total_min']} min")
    col3.metric("Costo Estimado", f"{res['costo_total_bs']} Bs")
    col4.metric("Distancia", f"{res['distancia_total_km']} km")

    if res["ruta"]:
        st.subheader(f"Itinerario Recomendado (Clúster de Usuario #{res['cluster_id']})")
        df_ruta = pd.DataFrame(res["ruta"])[
            ["nombre", "categoria", "hora_llegada", "hora_salida", "traslado_min", "costo_bs", "puntaje_final"]
        ]
        st.dataframe(df_ruta, use_container_width=True)

        map_path = os.path.join(base_dir, "ruta_turistica_scz.html")
        generate_route_map(res, output_html=map_path)
        with open(map_path, "r", encoding="utf-8") as f:
            html_map = f.read()
        st.subheader("Mapa Interactivo de la Ruta")
        components.html(html_map, height=500)
    else:
        st.warning(res["mensaje"])