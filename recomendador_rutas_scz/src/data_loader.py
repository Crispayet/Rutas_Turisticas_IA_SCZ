from pathlib import Path
import pandas as pd


REQUIRED_LUGARES_COLS = [
    "id",
    "nombre",
    "categoria",
    "etiquetas",
    "perfil_ideal",
    "duracion_horas",
    "bajo_techo",
    "popularidad",
    "horario_apertura",
    "horario_cierre",
    "latitud",
    "longitud",
    "descripcion",
]


def cargar_lugares(csv_path: str | Path = "data/lugares_scz.csv") -> pd.DataFrame:
    """Carga y valida el catalogo de lugares turisticos."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {path}")

    df = pd.read_csv(path, dtype={"horario_apertura": str, "horario_cierre": str})
    faltantes = [c for c in REQUIRED_LUGARES_COLS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en lugares_scz.csv: {faltantes}")

    df = df.copy()
    df["id"] = pd.to_numeric(df["id"]).astype(int)
    df["duracion_horas"] = pd.to_numeric(df["duracion_horas"]).astype(float)
    df["bajo_techo"] = pd.to_numeric(df["bajo_techo"]).astype(int)
    df["popularidad"] = pd.to_numeric(df["popularidad"]).astype(float)
    df["latitud"] = pd.to_numeric(df["latitud"]).astype(float)
    df["longitud"] = pd.to_numeric(df["longitud"]).astype(float)

    df["categoria"] = df["categoria"].astype(str).str.strip().str.lower()
    df["perfil_ideal"] = df["perfil_ideal"].astype(str).str.strip().str.lower()
    df["etiquetas_texto"] = df["etiquetas"].fillna("").astype(str).str.replace("|", " ", regex=False)

    return df.reset_index(drop=True)


def cargar_entrenamiento_intenciones(csv_path: str | Path = "data/entrenamiento_intenciones.csv") -> pd.DataFrame:
    """Carga frases de ejemplo etiquetadas para entrenar el clasificador de intencion."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {path}")
    return pd.read_csv(path)
