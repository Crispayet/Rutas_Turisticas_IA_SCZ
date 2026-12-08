# Asistente IA de Rutas Turisticas - Santa Cruz de la Sierra

Aplicacion web interactiva construida con **Streamlit**, **scikit-learn**, **Pandas**, **NumPy** y **Folium** para recomendar rutas turisticas personalizadas en Santa Cruz de la Sierra mediante lenguaje natural.

link del video explicativo: https://youtu.be/T8vLVJwii2I

## Novedades incluidas (v6)
- **Persistencia real del punto de partida personalizado:** la opcion `"Personalizado (elegir en mapa / coordenadas)"` se mantiene activa al hacer clic en el mapa modal o al confirmar las coordenadas, sin volver al punto predeterminado.
- **Mapa principal estable:** `returned_objects=[]` evita recargas innecesarias al mover o hacer zoom en el mapa de la ruta.
- Catalogo de **100 lugares** en Santa Cruz de la Sierra (`data/lugares_scz.csv`) y tiempos/distancias reales por calle (OSRM).

## Ejecucion
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
