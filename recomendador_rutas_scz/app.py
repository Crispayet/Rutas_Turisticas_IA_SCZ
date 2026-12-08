import folium
import streamlit as st
from streamlit_folium import st_folium

from src.data_loader import cargar_entrenamiento_intenciones, cargar_lugares
from src.map_visualizer import generar_mapa_ruta
from src.recommender_ai import RecomendadorTuristicoIA
from src.route_builder import construir_ruta


st.set_page_config(page_title="Rutas Turisticas IA - Santa Cruz", layout="wide")

st.markdown(
    """
    <style>
        .stApp {
            background-color: #ffffff;
            color: #064e3b;
        }
        [data-testid="stSidebar"] {
            background-color: #dcfce7;
            border-right: 2px solid #16a34a;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label {
            color: #064e3b !important;
            font-weight: 600;
        }
        .perfil-banner {
            background: linear-gradient(135deg, #047857 0%, #16a34a 100%);
            color: #ffffff;
            padding: 16px 22px;
            border-radius: 12px;
            margin-bottom: 12px;
            box-shadow: 0 4px 10px rgba(4, 120, 87, 0.22);
        }
        .perfil-banner-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #d1fae5;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .perfil-banner-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.3;
        }
        .stat-card {
            background-color: #ecfdf5;
            border: 2px solid #16a34a;
            padding: 14px 18px;
            border-radius: 12px;
            box-shadow: 0 2px 6px rgba(22, 163, 74, 0.12);
            height: 100%;
            margin-bottom: 10px;
        }
        .stat-card-label {
            color: #047857;
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .stat-card-value {
            color: #064e3b;
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.25;
            word-wrap: break-word;
            overflow-wrap: break-word;
        }
        .stat-card-sub {
            color: #047857;
            font-size: 0.94rem;
            font-weight: 600;
            margin-top: 4px;
        }
        .stButton > button,
        .stFormSubmitButton > button {
            background-color: #047857;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-weight: 700;
        }
        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            background-color: #065f46;
            color: #ffffff;
        }
        [data-testid="stExpander"] {
            border: 1.5px solid #22c55e;
            border-radius: 10px;
            background-color: #f0fdf4;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Asistente IA de Rutas Turisticas - Santa Cruz de la Sierra")
st.caption("Describe que tipo de paseo buscas en el chat y la IA armara tu ruta personalizada con tiempos reales por calle.")

df_lugares = cargar_lugares()
df_intenciones = cargar_entrenamiento_intenciones()
motor_ia = RecomendadorTuristicoIA(df_lugares, df_intenciones)

PUNTOS_INICIO = {
    "Plaza 24 de Septiembre (Centro)": (-17.7833, -63.1821),
    "Ventura Mall (Equipetrol)": (-17.7546, -63.1984),
    "Parque Urbano Central": (-17.7755, -63.1856),
    "Terminal Bimodal": (-17.7888, -63.1614),
}

OPCION_PERSONALIZADA = "Personalizado (elegir en mapa / coordenadas)"
OPCIONES_ORIGEN = list(PUNTOS_INICIO.keys()) + [OPCION_PERSONALIZADA]

# Estado persistente del punto de partida
if "selector_punto_partida" not in st.session_state:
    st.session_state.selector_punto_partida = OPCIONES_ORIGEN[0]
if "origen_custom_lat" not in st.session_state:
    st.session_state.origen_custom_lat = -17.7833
if "origen_custom_lon" not in st.session_state:
    st.session_state.origen_custom_lon = -63.1821
if "modal_temp_lat" not in st.session_state:
    st.session_state.modal_temp_lat = -17.7833
if "modal_temp_lon" not in st.session_state:
    st.session_state.modal_temp_lon = -63.1821
if "ultimo_click_modal" not in st.session_state:
    st.session_state.ultimo_click_modal = None
if "abrir_modal_origen" not in st.session_state:
    st.session_state.abrir_modal_origen = False


def on_cambio_punto_partida():
    if st.session_state.selector_punto_partida == OPCION_PERSONALIZADA:
        st.session_state.modal_temp_lat = st.session_state.origen_custom_lat
        st.session_state.modal_temp_lon = st.session_state.origen_custom_lon
        st.session_state.abrir_modal_origen = True
    else:
        st.session_state.abrir_modal_origen = False


def on_cambio_coords_modal():
    st.session_state.modal_temp_lat = float(st.session_state.modal_lat_input)
    st.session_state.modal_temp_lon = float(st.session_state.modal_lon_input)


@st.dialog("Seleccionar punto de partida en el mapa", width="large")
def dialogo_seleccionar_origen():
    st.write("1. Haz clic en cualquier punto del mapa de Santa Cruz (o escribe las coordenadas abajo) y luego presiona **Confirmar este punto de partida**.")

    mapa_selector = folium.Map(
        location=[st.session_state.modal_temp_lat, st.session_state.modal_temp_lon],
        zoom_start=14,
        tiles="OpenStreetMap",
    )
    folium.Marker(
        location=[st.session_state.modal_temp_lat, st.session_state.modal_temp_lon],
        tooltip="Punto de partida seleccionado",
        popup=f"Inicio: ({st.session_state.modal_temp_lat:.5f}, {st.session_state.modal_temp_lon:.5f})",
        icon=folium.Icon(color="green", icon="crosshairs", prefix="fa"),
    ).add_to(mapa_selector)

    evento = st_folium(
        mapa_selector,
        use_container_width=True,
        height=430,
        key="mapa_modal_origen",
        returned_objects=["last_clicked"],
    )

    if evento and evento.get("last_clicked"):
        click_actual = (
            round(float(evento["last_clicked"]["lat"]), 5),
            round(float(evento["last_clicked"]["lng"]), 5),
        )
        if click_actual != st.session_state.ultimo_click_modal:
            st.session_state.ultimo_click_modal = click_actual
            st.session_state.modal_temp_lat = click_actual[0]
            st.session_state.modal_temp_lon = click_actual[1]
            st.session_state.modal_lat_input = click_actual[0]
            st.session_state.modal_lon_input = click_actual[1]
            st.rerun()

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.number_input(
            "Latitud",
            value=float(st.session_state.modal_temp_lat),
            format="%.5f",
            step=0.001,
            key="modal_lat_input",
            on_change=on_cambio_coords_modal,
        )
    with col_c2:
        st.number_input(
            "Longitud",
            value=float(st.session_state.modal_temp_lon),
            format="%.5f",
            step=0.001,
            key="modal_lon_input",
            on_change=on_cambio_coords_modal,
        )

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        if st.button("Confirmar este punto de partida", use_container_width=True, key="btn_confirmar_origen"):
            st.session_state.origen_custom_lat = round(float(st.session_state.modal_temp_lat), 5)
            st.session_state.origen_custom_lon = round(float(st.session_state.modal_temp_lon), 5)
            st.session_state.abrir_modal_origen = False
            st.rerun()
    with col_btn2:
        if st.button("Cerrar sin cambios", use_container_width=True, key="btn_cancelar_origen"):
            st.session_state.abrir_modal_origen = False
            st.rerun()


# Barra lateral para contexto operativo
with st.sidebar:
    st.header("Contexto de tu salida")
    punto_nombre = st.selectbox(
        "Punto de partida",
        OPCIONES_ORIGEN,
        key="selector_punto_partida",
        on_change=on_cambio_punto_partida,
    )

    if punto_nombre == OPCION_PERSONALIZADA:
        st.info(
            f"Inicio personalizado activo:\n"
            f"Lat: {st.session_state.origen_custom_lat:.5f} | "
            f"Lon: {st.session_state.origen_custom_lon:.5f}"
        )
        if st.button("Cambiar punto en mapa grande", use_container_width=True, key="btn_reabrir_modal"):
            st.session_state.modal_temp_lat = st.session_state.origen_custom_lat
            st.session_state.modal_temp_lon = st.session_state.origen_custom_lon
            st.session_state.abrir_modal_origen = True
            st.rerun()

        origen_lat = st.session_state.origen_custom_lat
        origen_lon = st.session_state.origen_custom_lon
    else:
        origen_lat, origen_lon = PUNTOS_INICIO[punto_nombre]

    clima = st.selectbox(
        "Clima actual / esperado",
        ["templado", "soleado", "calor_extremo", "lluvioso"],
    )
    hora_inicio = st.selectbox("Hora de inicio", ["08:00", "09:00", "10:00", "14:00", "16:00", "18:00"])
    horas_disponibles = st.slider("Tiempo disponible (horas)", 1.5, 10.0, 5.0, 0.5)

if punto_nombre == OPCION_PERSONALIZADA and st.session_state.abrir_modal_origen:
    dialogo_seleccionar_origen()

# Historial de chat en sesion
if "mensajes" not in st.session_state:
    st.session_state.mensajes = [
        {
            "role": "assistant",
            "content": "Hola! Cuentame que te gustaria hacer hoy en Santa Cruz (por ejemplo: 'Quiero caminar al aire libre, ver naturaleza y probar comida tipica' o 'Busco museos, arte y un cafe tranquilo').",
        }
    ]
if "ultima_consulta" not in st.session_state:
    st.session_state.ultima_consulta = "Quiero conocer lugares culturales, historia y caminar por espacios tranquilos"

# Entrada tipo chat en la parte inferior
prompt_usuario = st.chat_input("Escribe aqui lo que estas buscando para tu ruta...")
if prompt_usuario:
    st.session_state.ultima_consulta = prompt_usuario
    st.session_state.mensajes.append({"role": "user", "content": prompt_usuario})

contexto = {
    "mensaje_usuario": st.session_state.ultima_consulta,
    "clima": clima,
    "horas_disponibles": horas_disponibles,
    "hora_inicio": hora_inicio,
    "origen_lat": origen_lat,
    "origen_lon": origen_lon,
}

df_rankeado, analisis_ia = motor_ia.calcular_puntajes(contexto)
df_ruta, resumen = construir_ruta(
    df_rankeado,
    horas_disponibles=horas_disponibles,
    origen_lat=origen_lat,
    origen_lon=origen_lon,
)

if prompt_usuario:
    if df_ruta.empty:
        respuesta_bot = (
            f"Detecte el perfil **{analisis_ia['perfil_nombre']}** ({analisis_ia['confianza_pct']}% confianza), "
            "pero con ese horario no encontre paradas disponibles. Prueba ampliar las horas o cambiar la hora de inicio."
        )
    else:
        nombres = " -> ".join(df_ruta["nombre"].tolist())
        respuesta_bot = (
            f"Segun lo que buscas, la IA detecto el perfil **{analisis_ia['perfil_nombre']}** "
            f"(confianza: {analisis_ia['confianza_pct']}%, cluster #{analisis_ia['cluster_tematico']}). "
            f"Te arme una ruta de **{resumen['total_paradas']} paradas**: {nombres}."
        )
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta_bot})

# Tarjeta superior completa para que el Perfil IA detectado se lea integro sin recortes
st.markdown(
    f"""
    <div class="perfil-banner">
        <div class="perfil-banner-label">Perfil IA detectado (Confianza: {analisis_ia['confianza_pct']}%)</div>
        <div class="perfil-banner-value">{analisis_ia['perfil_nombre']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

subtitulo_inicio = (
    f"Personalizado ({origen_lat:.4f}, {origen_lon:.4f})"
    if punto_nombre == OPCION_PERSONALIZADA
    else punto_nombre.split(" (")[0]
)

# Dos tarjetas personalizadas debajo del perfil (sin recortar texto con "...")
col_m1, col_m2 = st.columns(2)
with col_m1:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-card-label">Paradas / Tiempo total (visita + viaje)</div>
            <div class="stat-card-value">{resumen['total_paradas']} paradas | {resumen['tiempo_total_horas']} h</div>
            <div class="stat-card-sub">{resumen['tiempo_visita_horas']} h de visita + {resumen['tiempo_traslado_horas']} h de viaje</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_m2:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-card-label">Recorrido vial total</div>
            <div class="stat-card-value">{resumen['distancia_total_km']} km</div>
            <div class="stat-card-sub">Inicio: {subtitulo_inicio}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Distribucion: MAPA MAS GRANDE A LA IZQUIERDA, CHAT + ITINERARIO A LA DERECHA
col_mapa, col_chat_ruta = st.columns([1.45, 1])

with col_mapa:
    st.subheader("Mapa de la Ruta")
    mapa, diag_vial = generar_mapa_ruta(df_ruta, origen_lat, origen_lon)
    st_folium(
        mapa,
        use_container_width=True,
        height=640,
        key="mapa_principal_ruta",
        returned_objects=[],
    )

    if diag_vial["tramos_calle"] > 0 and diag_vial["tramos_rectos"] == 0:
        st.success(
            f"Ruta por calles activada: {diag_vial['km_calle_total']} km reales "
            f"(~{diag_vial['min_calle_total']} min en auto)."
        )
    elif len(df_ruta) > 0:
        st.warning(
            f"Tramos por calle: {diag_vial['tramos_calle']} | En linea recta: {diag_vial['tramos_rectos']}."
        )
        if diag_vial["errores"]:
            st.caption(f"Detalle: {diag_vial['errores'][0]}")

with col_chat_ruta:
    st.subheader("Asistente IA (Chat)")
    contenedor_chat = st.container(height=240)
    with contenedor_chat:
        for msg in st.session_state.mensajes:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    st.subheader("Itinerario Recomendado")
    if df_ruta.empty:
        st.warning("No hay paradas que cumplan con las restricciones actuales.")
    else:
        for _, row in df_ruta.iterrows():
            modo_tramo = "por calle" if row.get("via_calle", False) else "estimado"
            with st.expander(f"#{row['orden']} - {row['nombre']} ({row['puntaje_final']}/100 pts)", expanded=True):
                st.write(row["descripcion"])
                st.write(
                    f"**Categoria:** {row['categoria'].capitalize()} | "
                    f"**Visita:** {row['duracion_horas']} h | "
                    f"**Viaje:** {row['tramo_min']} min ({row['tramo_km']} km {modo_tramo})"
                )

with st.expander("Ver detalle tecnico de evaluacion IA"):
    st.write(f"**Tokens clave extraidos por NLP:** `{analisis_ia['texto_procesado']}`")
    st.dataframe(
        df_rankeado[
            ["nombre", "categoria", "perfil_ideal", "duracion_horas", "score_ia", "score_clima", "puntaje_final"]
        ],
        use_container_width=True,
    )
