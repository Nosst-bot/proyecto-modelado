"""
model_training.py
-----------------
Definición y entrenamiento de modelos supervisados y no supervisados
para el dataset Bank Marketing.

Modelos supervisados:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Gradient Boosting
    - K-Nearest Neighbors
    - Support Vector Machine

Modelos no supervisados:
    - K-Means Clustering
    - DBSCAN
    - PCA (reducción de dimensionalidad)

Autor: Equipo SCY1101
Fecha: 2025
"""

import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODELS_DIR = "../models/trained_models"


# ─── Supervisados ─────────────────────────────────────────────────────────────
def get_supervised_models(random_state: int = RANDOM_STATE) -> dict:
    """
    Retorna un diccionario con instancias de modelos supervisados
    con hiperparámetros base (no optimizados).

    Parameters
    ----------
    random_state : int

    Returns
    -------
    dict
        {nombre_modelo: instancia_sklearn}
    """
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
            solver="lbfgs"
        ),
        "DecisionTree": DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
            max_depth=10
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=random_state,
            learning_rate=0.1
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=random_state,
            class_weight="balanced"
        )
    }
    return models


def train_model(model, X_train, y_train, model_name: str = "model"):
    """
    Entrena un modelo y lo retorna.

    Parameters
    ----------
    model : estimador sklearn
    X_train : array-like
    y_train : array-like
    model_name : str
        Nombre descriptivo para logs.

    Returns
    -------
    modelo entrenado
    """
    print(f"[TRAIN] Entrenando {model_name}...")
    model.fit(X_train, y_train)
    print(f"[TRAIN] {model_name} → listo.")
    return model


def train_all_supervised(X_train, y_train,
                          random_state: int = RANDOM_STATE) -> dict:
    """
    Entrena todos los modelos supervisados definidos en get_supervised_models().

    Parameters
    ----------
    X_train : array-like
    y_train : array-like
    random_state : int

    Returns
    -------
    dict
        {nombre: modelo_entrenado}
    """
    models = get_supervised_models(random_state)
    trained = {}
    for name, model in models.items():
        trained[name] = train_model(model, X_train, y_train, name)
    return trained


# ─── No supervisados ──────────────────────────────────────────────────────────
def train_kmeans(X, n_clusters: int = 3,
                 random_state: int = RANDOM_STATE) -> KMeans:
    """
    Entrena KMeans con n_clusters.

    Parameters
    ----------
    X : array-like
    n_clusters : int
    random_state : int

    Returns
    -------
    KMeans entrenado
    """
    km = KMeans(n_clusters=n_clusters, random_state=random_state,
                n_init=10, max_iter=300)
    km.fit(X)
    print(f"[KMEANS] Inercia: {km.inertia_:.2f}")
    return km


def train_dbscan(X, eps: float = 0.5, min_samples: int = 5) -> DBSCAN:
    """
    Entrena DBSCAN con los parámetros dados.

    Parameters
    ----------
    X : array-like
    eps : float
    min_samples : int

    Returns
    -------
    DBSCAN entrenado (fit)
    """
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    db.fit(X)
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = list(db.labels_).count(-1)
    print(f"[DBSCAN] Clusters: {n_clusters} | Ruido: {n_noise}")
    return db


def train_pca(X, n_components: int = 2) -> PCA:
    """
    Aplica PCA para reducción de dimensionalidad.

    Parameters
    ----------
    X : array-like
    n_components : int

    Returns
    -------
    PCA ajustado
    """
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X)
    explained = pca.explained_variance_ratio_.sum()
    print(f"[PCA] Varianza explicada con {n_components} componentes: {explained:.3f}")
    return pca


def elbow_method(X, k_range=range(2, 11),
                 random_state: int = RANDOM_STATE) -> dict:
    """
    Calcula inercia para distintos valores de k (método del codo).

    Parameters
    ----------
    X : array-like
    k_range : iterable
    random_state : int

    Returns
    -------
    dict {k: inercia}
    """
    inertias = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        km.fit(X)
        inertias[k] = km.inertia_
    return inertias


# ─── Persistencia ─────────────────────────────────────────────────────────────
def save_model(model, filename: str, directory: str = MODELS_DIR) -> str:
    """
    Serializa un modelo entrenado con joblib.

    Parameters
    ----------
    model : estimador sklearn
    filename : str
        Nombre del archivo (sin extensión).
    directory : str

    Returns
    -------
    str
        Ruta donde se guardó el archivo.
    """
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{filename}.pkl")
    joblib.dump(model, path)
    print(f"[SAVE] Modelo guardado en: {path}")
    return path


def load_model(filename: str, directory: str = MODELS_DIR):
    """
    Carga un modelo serializado.

    Parameters
    ----------
    filename : str
    directory : str

    Returns
    -------
    modelo deserializado

    Raises
    ------
    FileNotFoundError
    """
    path = os.path.join(directory, f"{filename}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el modelo en: {path}")
    return joblib.load(path)


def save_all_models(trained_models: dict, directory: str = MODELS_DIR):
    """
    Guarda todos los modelos de un diccionario.

    Parameters
    ----------
    trained_models : dict {nombre: modelo}
    directory : str
    """
    for name, model in trained_models.items():
        save_model(model, name, directory)
