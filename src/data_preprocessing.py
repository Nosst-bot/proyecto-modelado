"""
data_preprocessing.py
---------------------
Funciones de limpieza, transformación y preparación del dataset
Bank Marketing (bank-additional-full.csv).

Autor: Equipo SCY1101
Fecha: 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# ─── Constantes ───────────────────────────────────────────────────────────────
DATA_PATH = "../data/bank-additional-full.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10  # Del total

CATEGORICAL_COLS = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month",
    "day_of_week", "poutcome"
]
NUMERICAL_COLS = [
    "age", "duration", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed"
]
TARGET_COL = "y"

EDUCATION_ORDER = [
    "illiterate", "basic.4y", "basic.6y", "basic.9y",
    "high.school", "professional.course", "university.degree", "unknown"
]


# ─── Carga ─────────────────────────────────────────────────────────────────────
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Carga el dataset desde disco.

    Parameters
    ----------
    path : str
        Ruta al archivo CSV (separador ';').

    Returns
    -------
    pd.DataFrame
        DataFrame crudo sin modificaciones.

    Raises
    ------
    FileNotFoundError
        Si el archivo no existe en la ruta indicada.
    """
    try:
        df = pd.read_csv(path, sep=";")
        print(f"[INFO] Dataset cargado: {df.shape[0]:,} filas × {df.shape[1]} columnas")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"No se encontró el archivo en: {path}")


# ─── Inspección básica ─────────────────────────────────────────────────────────
def basic_info(df: pd.DataFrame) -> dict:
    """
    Devuelve un resumen del DataFrame (shape, nulos, duplicados, tipos).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict
        Diccionario con métricas de calidad.
    """
    info = {
        "shape": df.shape,
        "nulls": df.isnull().sum().to_dict(),
        "duplicates": df.duplicated().sum(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "unknown_counts": {
            col: (df[col] == "unknown").sum()
            for col in df.select_dtypes(include="object").columns
        }
    }
    return info


# ─── Limpieza ──────────────────────────────────────────────────────────────────
def handle_unknowns(df: pd.DataFrame, strategy: str = "mode") -> pd.DataFrame:
    """
    Reemplaza valores 'unknown' en columnas categóricas.

    Parameters
    ----------
    df : pd.DataFrame
    strategy : str
        'mode'  → reemplaza con la moda de cada columna.
        'keep'  → no modifica nada.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    if strategy == "mode":
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                mode_val = df[col][df[col] != "unknown"].mode()
                if not mode_val.empty:
                    df[col] = df[col].replace("unknown", mode_val[0])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina filas duplicadas exactas."""
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Duplicados eliminados: {before - len(df)}")
    return df


# ─── Encoding ─────────────────────────────────────────────────────────────────
def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Codifica la variable objetivo 'y' (yes=1, no=0).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Con columna 'y' binaria.
    """
    df = df.copy()
    df["y"] = df["y"].map({"yes": 1, "no": 0})
    return df


def encode_features(df: pd.DataFrame, ordinal_education: bool = True) -> pd.DataFrame:
    """
    Codifica variables categóricas.

    - 'education' → OrdinalEncoder (hay orden natural).
    - Resto de categóricas → LabelEncoder.
    - Variables binarias (yes/no) → 1/0.

    Parameters
    ----------
    df : pd.DataFrame
    ordinal_education : bool
        Si True, usa codificación ordinal para educación.

    Returns
    -------
    pd.DataFrame
        Con todas las columnas numéricas.
    """
    df = df.copy()

    # Variables binarias
    for col in ["default", "housing", "loan"]:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0, "unknown": -1})

    # Educación ordinal
    if ordinal_education and "education" in df.columns:
        oe = OrdinalEncoder(categories=[EDUCATION_ORDER],
                            handle_unknown="use_encoded_value",
                            unknown_value=-1)
        df["education"] = oe.fit_transform(df[["education"]])

    # Resto de categóricas
    label_cols = [c for c in CATEGORICAL_COLS
                  if c not in ["default", "housing", "loan", "education"]
                  and c in df.columns]
    le = LabelEncoder()
    for col in label_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


# ─── Scaling ──────────────────────────────────────────────────────────────────
def scale_features(X_train: pd.DataFrame,
                   X_test: pd.DataFrame,
                   X_val: pd.DataFrame = None):
    """
    Aplica StandardScaler ajustado sólo en train.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
    X_val : pd.DataFrame, opcional

    Returns
    -------
    tuple
        (X_train_sc, X_test_sc [, X_val_sc], scaler)
    """
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_sc = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns)
    if X_val is not None:
        X_val_sc = pd.DataFrame(
            scaler.transform(X_val), columns=X_val.columns)
        return X_train_sc, X_test_sc, X_val_sc, scaler
    return X_train_sc, X_test_sc, scaler


# ─── Feature engineering ──────────────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea variables derivadas relevantes para el negocio.

    Nuevas columnas:
    - 'was_contacted_before': 1 si pdays != 999.
    - 'duration_min': duración en minutos.
    - 'age_group': grupo etario (bins).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df["duration_min"] = df["duration"] / 60
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=[0, 1, 2, 3, 4, 5]
    ).astype(int)
    return df


# ─── Split ────────────────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame,
               test_size: float = TEST_SIZE,
               random_state: int = RANDOM_STATE):
    """
    Divide el DataFrame en train/test estratificado.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame completo (con target ya codificado).
    test_size : float
    random_state : int

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    print(f"[INFO] Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"[INFO] Tasa positiva train: {y_train.mean():.3f} | test: {y_test.mean():.3f}")
    return X_train, X_test, y_train, y_test


# ─── Pipeline completo ────────────────────────────────────────────────────────
def full_preprocessing_pipeline(path: str = DATA_PATH,
                                 scale: bool = True,
                                 add_eng: bool = True):
    """
    Ejecuta el pipeline completo de preprocesamiento.

    Steps:
    1. Carga
    2. Elimina duplicados
    3. Maneja 'unknown'
    4. Feature engineering (opcional)
    5. Encoding
    6. Split train/test
    7. Scaling (opcional)

    Parameters
    ----------
    path : str
    scale : bool
    add_eng : bool

    Returns
    -------
    dict con claves:
        X_train, X_test, y_train, y_test, scaler (si scale=True), df_clean
    """
    df = load_data(path)
    df = remove_duplicates(df)
    df = handle_unknowns(df, strategy="mode")
    df = encode_target(df)
    if add_eng:
        df = add_features(df)
    df = encode_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    result = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "df_clean": df
    }

    if scale:
        X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)
        result.update({
            "X_train": X_train_sc,
            "X_test": X_test_sc,
            "scaler": scaler
        })

    return result
