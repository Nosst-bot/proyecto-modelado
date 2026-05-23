"""
model_evaluation.py
-------------------
Funciones de evaluación, comparación e interpretación de modelos
para clasificación binaria (Bank Marketing).

Métricas:  Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
Visualizaciones: Matriz de confusión, Curva ROC, Feature importance,
                 Comparación de modelos.

Autor: Equipo SCY1101
Fecha: 2025
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings("ignore")

PLOTS_DIR = "../results/plots"
METRICS_DIR = "../results/metrics"
RANDOM_STATE = 42


# ─── Métricas individuales ────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test,
                   model_name: str = "model",
                   threshold: float = 0.5) -> dict:
    """
    Calcula métricas estándar para un modelo de clasificación binaria.

    Parameters
    ----------
    model : estimador sklearn entrenado
    X_test : array-like
    y_test : array-like
    model_name : str
    threshold : float
        Umbral de decisión para probabilidades.

    Returns
    -------
    dict con accuracy, precision, recall, f1, roc_auc, pr_auc
    """
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc  = average_precision_score(y_test, y_prob)
    else:
        y_pred  = model.predict(X_test)
        y_prob  = None
        roc_auc = None
        pr_auc  = None

    metrics = {
        "model":     model_name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc,
        "pr_auc":    pr_auc,
    }
    return metrics


def cross_validate_model(model, X, y,
                          cv: int = 5,
                          scoring: str = "roc_auc") -> dict:
    """
    Valida un modelo con K-Fold estratificado.

    Parameters
    ----------
    model : estimador sklearn
    X, y : array-like
    cv : int
    scoring : str

    Returns
    -------
    dict con mean, std y scores individuales
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    return {
        "mean": scores.mean(),
        "std":  scores.std(),
        "scores": scores.tolist()
    }


# ─── Comparación múltiple ─────────────────────────────────────────────────────
def compare_models(trained_models: dict,
                   X_test, y_test) -> pd.DataFrame:
    """
    Evalúa todos los modelos del diccionario y devuelve una tabla comparativa.

    Parameters
    ----------
    trained_models : dict {nombre: modelo_entrenado}
    X_test, y_test : array-like

    Returns
    -------
    pd.DataFrame
        Tabla de métricas ordenada por F1 descendente.
    """
    rows = []
    for name, model in trained_models.items():
        m = evaluate_model(model, X_test, y_test, model_name=name)
        rows.append(m)
    df = pd.DataFrame(rows).set_index("model")
    df = df.sort_values("f1", ascending=False)
    return df


# ─── Visualizaciones ─────────────────────────────────────────────────────────
def plot_confusion_matrix(model, X_test, y_test,
                           model_name: str = "model",
                           save_dir: str = PLOTS_DIR):
    """
    Genera y guarda la matriz de confusión normalizada.

    Parameters
    ----------
    model : estimador sklearn entrenado
    X_test, y_test : array-like
    model_name : str
    save_dir : str
    """
    os.makedirs(save_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=["No suscribe", "Suscribe"],
                yticklabels=["No suscribe", "Suscribe"], ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusión — {model_name}")
    plt.tight_layout()
    path = os.path.join(save_dir, f"cm_{model_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_roc_curves(trained_models: dict,
                    X_test, y_test,
                    save_dir: str = PLOTS_DIR):
    """
    Traza curvas ROC para todos los modelos en un solo gráfico.

    Parameters
    ----------
    trained_models : dict
    X_test, y_test : array-like
    save_dir : str
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Random")

    for name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.set_xlabel("Tasa de Falsos Positivos")
    ax.set_ylabel("Tasa de Verdaderos Positivos")
    ax.set_title("Curvas ROC — Comparación de Modelos")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_metrics_comparison(metrics_df: pd.DataFrame,
                             save_dir: str = PLOTS_DIR):
    """
    Gráfico de barras agrupadas con las principales métricas por modelo.

    Parameters
    ----------
    metrics_df : pd.DataFrame (output de compare_models)
    save_dir : str
    """
    os.makedirs(save_dir, exist_ok=True)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    df = metrics_df[cols].dropna(axis=1)

    x = np.arange(len(df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, col in enumerate(df.columns):
        ax.bar(x + i * width, df[col], width, label=col.upper())

    ax.set_xticks(x + width * (len(df.columns) - 1) / 2)
    ax.set_xticklabels(df.index, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Comparación de Métricas por Modelo")
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(save_dir, "metrics_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_feature_importance(model, feature_names: list,
                             model_name: str = "model",
                             top_n: int = 15,
                             save_dir: str = PLOTS_DIR):
    """
    Grafica las N variables más importantes (para modelos basados en árboles).

    Parameters
    ----------
    model : RandomForest o GradientBoosting entrenado
    feature_names : list
    model_name : str
    top_n : int
    save_dir : str
    """
    os.makedirs(save_dir, exist_ok=True)
    if not hasattr(model, "feature_importances_"):
        print(f"[WARN] {model_name} no tiene feature_importances_.")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_names[::-1], top_vals[::-1], color="steelblue")
    ax.set_xlabel("Importancia")
    ax.set_title(f"Top {top_n} Variables — {model_name}")
    plt.tight_layout()
    path = os.path.join(save_dir, f"importance_{model_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


# ─── Reporte ──────────────────────────────────────────────────────────────────
def save_metrics_csv(metrics_df: pd.DataFrame,
                     filename: str = "metrics_summary.csv",
                     directory: str = METRICS_DIR):
    """
    Guarda la tabla de métricas en CSV.

    Parameters
    ----------
    metrics_df : pd.DataFrame
    filename : str
    directory : str
    """
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    metrics_df.to_csv(path)
    print(f"[SAVE] Métricas guardadas en: {path}")
    return path


def print_classification_report(model, X_test, y_test, model_name: str = ""):
    """
    Imprime el reporte de clasificación detallado de sklearn.

    Parameters
    ----------
    model : estimador sklearn entrenado
    X_test, y_test : array-like
    model_name : str
    """
    y_pred = model.predict(X_test)
    print(f"\n{'='*50}")
    print(f"Reporte de Clasificación: {model_name}")
    print('='*50)
    print(classification_report(
        y_test, y_pred,
        target_names=["No suscribe (0)", "Suscribe (1)"]
    ))
