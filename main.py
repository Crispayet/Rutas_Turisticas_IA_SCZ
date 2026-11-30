import os
from src.recommender_engine import TouristRouteRecommender
from src.map_visualizer import generate_route_map


def mostrar_banner():
    print("=" * 72)
    print("  SISTEMA RECOMENDADOR DE RUTAS TURÍSTICAS PERSONALIZADAS CON IA")
    print("  Ciudad: Santa Cruz de la Sierra | Universidad NUR - Programación IV")
    print("=" * 72)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    places_path = os.path.join(base_dir, "data", "lugares.csv")
    ratings_path = os.path.join(base_dir, "data", "usuarios_ratings.csv")

    recommender = TouristRouteRecommender(places_path, ratings_path)

    mostrar_banner()
    print("\nEjemplos de intereses: 'historia arte museo cafe', 'naturaleza animales familia', 'comida tipica compras'")
    intereses = input("1. Describe tus intereses turísticos: ").strip()
    if not intereses:
        intereses = "historia cultura comida tipica cafe"

    try:
        horas = float(input("2. ¿Cuántas horas tienes disponibles? (ej. 5): ").strip() or 5)
    except ValueError:
        horas = 5.0

    try:
        presupuesto = float(input("3. Presupuesto máximo en Bs (ej. 200): ").strip() or 200)
    except ValueError:
        presupuesto = 200.0

    clima = input("4. Clima actual (soleado / nublado / lluvioso) [soleado]: ").strip().lower() or "soleado"

    try:
        hora_inicio = int(input("5. Hora de inicio del recorrido (formato 24h, ej. 9): ").strip() or 9)
    except ValueError:
        hora_inicio = 9

    resultado = recommender.recommend_route(
        interests_text=intereses,
        available_hours=horas,
        max_budget_bs=presupuesto,
        weather=clima,
        start_hour=hora_inicio,
    )

    print("\n" + "-" * 72)
    print(f"Perfil asignado por Clustering (K-Means): Clúster #{resultado['cluster_id']}")
    print(f"Estado: {resultado['mensaje']}")
    print("-" * 72)

    if resultado["ruta"]:
        for idx, parada in enumerate(resultado["ruta"], start=1):
            print(
                f"{idx}. {parada['nombre']} [{parada['categoria']} - {parada['subcategoria']}]\n"
                f"   Horario: {parada['hora_llegada']} a {parada['hora_salida']} "
                f"(Traslado: {parada['traslado_min']} min / {parada['distancia_tramo_km']} km)\n"
                f"   Costo estimado: {parada['costo_bs']} Bs | Score Híbrido IA: {parada['puntaje_final']:.3f}"
            )

        print("-" * 72)
        print(f"RESUMEN DEL ITINERARIO:")
        print(f"  • Tiempo total invertido : {resultado['tiempo_total_min']} min ({resultado['tiempo_total_min']/60:.1f} hrs)")
        print(f"  • Costo total estimado   : {resultado['costo_total_bs']} Bs")
        print(f"  • Distancia recorrida    : {resultado['distancia_total_km']} km")

        map_file = os.path.join(base_dir, "ruta_turistica_scz.html")
        generate_route_map(resultado, output_html=map_file)
        print(f"  • Mapa interactivo creado: {map_file}")
    print("=" * 72)


if __name__ == "__main__":
    main()