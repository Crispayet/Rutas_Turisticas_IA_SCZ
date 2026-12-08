# Sistema Recomendador de Rutas Turísticas Personalizadas con IA
**Materia:** Programación IV - Universidad NUR  
**Ciudad:** Santa Cruz de la Sierra, Bolivia  
link del video explicativo: https://youtu.be/T8vLVJwii2I

## Arquitectura del Sistema
1. **Filtrado Basado en Contenido:** Vectorización `TF-IDF` sobre categorías, subcategorías y etiquetas semánticas + `Similitud del Coseno`.
2. **Filtrado Colaborativo:** Descomposición en Valores Singular (`TruncatedSVD`) sobre matriz histórica de valoraciones.
3. **Clustering de Perfiles:** Algoritmo `K-Means` (`k=4`) para agrupar perfiles turísticos.
4. **Motor Contextual y Optimización:** Filtrado por clima (`apto_lluvia`) y horarios de atención, ponderación multicriterio y optimización secuencial mediante distancia geodésica **Haversine**.

## Ejecución
```bash
pip install -r requirements.txt
# Opción 1: Consola + Mapa HTML
python main.py

# Opción 2: Interfaz Web Interactiva
streamlit run app_web.py
```
