"""
hyperparameter_tuning.py
------------------------
Funciones para optimización de hiperparámetros con GridSearchCV
y RandomizedSearchCV. Incluye espacios de búsqueda definidos
para cada modelo del proyecto.

Autor: Equipo SCY1101
Fecha: 2025
"""

import numpy as np
import pandas as pd
import os
import json
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
CV_FOLDS     = 5
SCORING      = "roc_auc"
RESULTS_DIR  = "../results/metrics"


# ─── Espacios de búsqueda ─────────────────────────────────────────────────────
PARAM_GRIDS = {
    "LogisticRegression": {
        "C":       [0.01, 0.1, 1, 10, 100],
        "penalty": ["l2"],
        "solver":  ["lbfgs"],
        "max_iter": [1000]
    },
    "DecisionTree": {
        "max_depth":        [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf":  [1, 2, 5],
        "criterion":        ["gini", "entropy"]
    },
    "RandomForest": {
        "n_estimators":     [50, 100, 200],
        "max_depth":        [5, 10, None],
        "min_samples_split": [2, 5],
        "max_features":     ["sqrt", "log2"]
    },
    "GradientBoosting": {
        "n_estimators":  [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth":     [3, 5, 7],
        "subsample":     [0.7, 0.8, 1.0]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 11, 15, 21],
        "metric":      ["euclidean", "manhattan"],
        "weights":     ["uniform", "distance"]
    }
}

PARAM_DISTRIBUTIONS = {
    "LogisticRegression": {
        "C": np.logspace(-3, 3, 50),
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "max_iter": [1000]
    },
    "DecisionTree": {
        "max_depth":        [3, 5, 7, 10, 15, None],
        "min_samples_split": np.arange(2, 30),
        "min_samples_leaf":  np.arange(1, 15),
        "criterion":        ["gini", "entropy"]
    },
    "RandomForest": {
        "n_estimators":      np.arange(50, 300, 25),
        "max_depth":         [5, 10, 15, 20, None],
        "min_samples_split": np.arange(2, 20),
        "max_features":      ["sqrt", "log2", 0.5]
    },
    "GradientBoosting": {
        "n_estimators":   np.arange(50, 300, 25),
        "learning_rate":  np.logspace(-2, 0, 20),
        "max_depth":      [2, 3, 5, 7],
        "subsample":      np.linspace(0.5, 1.0, 10),
        "min_samples_split": np.arange(2, 20)
    },
    "KNN": {
        "n_neighbors": np.arange(1, 31),
        "metric":      ["euclidean", "manhattan", "chebyshev"],
        "weights":     ["uniform", "distance"]
    }
}


# ─── GridSearchCV ─────────────────────────────────────────────────────────────
def grid_search(model, param_grid: dict,
                X_train, y_train,
                cv: int = CV_FOLDS,
                scoring: str = SCORING) -> GridSearchCV:
    """
    Aplica búsqueda exhaustiva de hiperparámetros.

    Parameters
    ----------
    model : estimador sklearn (sin entrenar)
    param_grid : dict
    X_train, y_train : array-like
    cv : int
    scoring : str

    Returns
    -------
    GridSearchCV ajustado
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=skf,
        scoring=scoring,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=True
    )
    gs.fit(X_train, y_train)
    print(f"[GridSearch] Mejor {scoring}: {gs.best_score_:.4f}")
    print(f"[GridSearch] Mejores parámetros: {gs.best_params_}")
    return gs


# ─── RandomizedSearchCV ───────────────────────────────────────────────────────
def random_search(model, param_distributions: dict,
                  X_train, y_train,
                  n_iter: int = 50,
                  cv: int = CV_FOLDS,
                  scoring: str = SCORING) -> RandomizedSearchCV:
    """
    Aplica búsqueda aleatoria de hiperparámetros.

    Parameters
    ----------
    model : estimador sklearn (sin entrenar)
    param_distributions : dict
    X_train, y_train : array-like
    n_iter : int
        Número de combinaciones a probar.
    cv : int
    scoring : str

    Returns
    -------
    RandomizedSearchCV ajustado
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rs = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=skf,
        scoring=scoring,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=True
    )
    rs.fit(X_train, y_train)
    print(f"[RandomSearch] Mejor {scoring}: {rs.best_score_:.4f}")
    print(f"[RandomSearch] Mejores parámetros: {rs.best_params_}")
    return rs


# ─── Búsqueda para un modelo específico ──────────────────────────────────────
def tune_model(model_name: str,
               base_model,
               X_train, y_train,
               method: str = "random",
               n_iter: int = 30) -> dict:
    """
    Optimiza hiperparámetros de un modelo y devuelve resultados.

    Parameters
    ----------
    model_name : str
        Debe coincidir con una clave en PARAM_GRIDS / PARAM_DISTRIBUTIONS.
    base_model : estimador sklearn sin entrenar
    X_train, y_train : array-like
    method : str
        'grid' → GridSearchCV | 'random' → RandomizedSearchCV
    n_iter : int
        (Solo para method='random')

    Returns
    -------
    dict con: best_model, best_params, best_score, cv_results
    """
    if model_name not in PARAM_GRIDS:
        raise ValueError(f"Modelo '{model_name}' no tiene espacio de búsqueda definido.")

    if method == "grid":
        searcher = grid_search(
            base_model, PARAM_GRIDS[model_name], X_train, y_train
        )
    elif method == "random":
        searcher = random_search(
            base_model, PARAM_DISTRIBUTIONS[model_name],
            X_train, y_train, n_iter=n_iter
        )
    else:
        raise ValueError("method debe ser 'grid' o 'random'")

    return {
        "best_model":  searcher.best_estimator_,
        "best_params": searcher.best_params_,
        "best_score":  searcher.best_score_,
        "cv_results":  pd.DataFrame(searcher.cv_results_)
    }


# ─── Optimización masiva ──────────────────────────────────────────────────────
def tune_all_models(base_models: dict,
                    X_train, y_train,
                    method: str = "random",
                    n_iter: int = 30) -> dict:
    """
    Optimiza todos los modelos del diccionario.

    Parameters
    ----------
    base_models : dict {nombre: modelo_sklearn}
    X_train, y_train : array-like
    method : str
    n_iter : int

    Returns
    -------
    dict {nombre: resultado_de_tune_model}
    """
    results = {}
    for name, model in base_models.items():
        if name not in PARAM_GRIDS:
            print(f"[SKIP] {name}: sin espacio de búsqueda definido.")
            continue
        print(f"\n{'─'*40}")
        print(f"Optimizando: {name} (method={method})")
        results[name] = tune_model(name, model, X_train, y_train,
                                   method=method, n_iter=n_iter)
    return results


# ─── Persistencia de resultados ───────────────────────────────────────────────
def save_tuning_results(tuning_results: dict,
                        filename: str = "tuning_results.json",
                        directory: str = RESULTS_DIR):
    """
    Guarda los mejores parámetros y scores en JSON.

    Parameters
    ----------
    tuning_results : dict (output de tune_all_models)
    filename : str
    directory : str
    """
    os.makedirs(directory, exist_ok=True)
    summary = {
        name: {
            "best_params": {
                k: (int(v) if isinstance(v, np.integer) else
                    float(v) if isinstance(v, np.floating) else v)
                for k, v in res["best_params"].items()
            },
            "best_score": float(res["best_score"])
        }
        for name, res in tuning_results.items()
    }
    path = os.path.join(directory, filename)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVE] Resultados de tuning guardados en: {path}")
    return path


def compare_before_after(base_models: dict,
                          tuned_results: dict,
                          X_test, y_test) -> pd.DataFrame:
    """
    Compara métricas antes y después de optimización.

    Parameters
    ----------
    base_models : dict {nombre: modelo_entrenado_base}
    tuned_results : dict (output de tune_all_models)
    X_test, y_test : array-like

    Returns
    -------
    pd.DataFrame con columnas: model, roc_auc_base, roc_auc_tuned, delta
    """
    from sklearn.metrics import roc_auc_score
    rows = []
    for name in tuned_results:
        if name not in base_models:
            continue
        base = base_models[name]
        tuned = tuned_results[name]["best_model"]

        auc_base = (roc_auc_score(y_test, base.predict_proba(X_test)[:, 1])
                    if hasattr(base, "predict_proba") else None)
        auc_tuned = roc_auc_score(y_test, tuned.predict_proba(X_test)[:, 1])

        rows.append({
            "model": name,
            "roc_auc_base":  round(auc_base, 4) if auc_base else None,
            "roc_auc_tuned": round(auc_tuned, 4),
            "delta": round(auc_tuned - auc_base, 4) if auc_base else None
        })

    return pd.DataFrame(rows).set_index("model")
