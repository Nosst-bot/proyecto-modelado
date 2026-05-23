# Proyecto Modelado — SCY1101 Programación para la Ciencia de Datos

## Descripción

Solución completa de Machine Learning para predecir si un cliente de un banco suscribirá un depósito a plazo fijo, basado en el dataset **Bank Marketing** (UCI Repository). El proyecto implementa modelos supervisados y no supervisados, con comparación rigurosa y optimización de hiperparámetros.

**Variable objetivo:** `y` — ¿El cliente suscribió un depósito a plazo? (1 = sí, 0 = no)

---

## Estructura del Proyecto

```
proyecto_modelado/
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb       # EDA y detección de patrones
│   ├── 02_supervised_modeling.ipynb        # Implementación de modelos
│   ├── 03_model_evaluation.ipynb           # Evaluación comparativa
│   ├── 04_hyperparameter_optimization.ipynb # Optimización de hiperparámetros
│   └── 05_final_analysis.ipynb             # Integración y análisis final
│
├── src/
│   ├── data_preprocessing.py               # Limpieza y transformación de datos
│   ├── model_training.py                   # Definición y entrenamiento de modelos
│   ├── model_evaluation.py                 # Funciones de evaluación y visualización
│   └── hyperparameter_tuning.py            # GridSearchCV / RandomizedSearchCV
│
├── data/
│   └── bank-additional-full.csv            # Dataset original (41,188 registros)
│
├── models/
│   └── trained_models/                     # Modelos serializados (.pkl)
│
├── results/
│   ├── metrics/                            # CSVs y JSONs de métricas
│   ├── plots/                              # Visualizaciones generadas
│   └── reports/                            # Informe técnico
│
└── README.md
```

---

## Dataset

- **Fuente:** UCI Machine Learning Repository — Bank Marketing Dataset
- **Registros:** 41,188 (tras eliminar 12 duplicados)
- **Features:** 20 variables originales + 3 derivadas
- **Desbalance:** 88.7% clase 0 / 11.3% clase 1

---

## Modelos Implementados

### Supervisados (clasificación)
| Modelo | Justificación |
|---|---|
| Logistic Regression | Baseline interpretable, óptimo para clasificación binaria lineal |
| Decision Tree | Interpretable, captura relaciones no lineales |
| Random Forest | Ensemble que reduce varianza, robusto ante outliers |
| Gradient Boosting | Mejor performance predictiva, maneja desbalance |
| K-Nearest Neighbors | No paramétrico, referencia de comparación |
| SVM (RBF) | Robusto en espacios de alta dimensión con kernel |

### No Supervisados
| Técnica | Uso |
|---|---|
| K-Means | Segmentación de clientes |
| DBSCAN | Detección de outliers y clusters no esféricos |
| PCA | Reducción de dimensionalidad para visualización |

---

## Resultados Principales

| Modelo | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| GradientBoosting | 0.918 | 0.554 | 0.603 | **0.950** |
| LogisticRegression | 0.857 | 0.890 | 0.583 | 0.935 |
| RandomForest | 0.912 | 0.499 | 0.562 | 0.946 |
| DecisionTree | 0.861 | 0.859 | 0.582 | 0.897 |
| KNN | 0.906 | 0.438 | 0.512 | 0.873 |
| SVM | 0.901 | 0.456 | 0.509 | 0.936 |

**Mejor modelo:** Gradient Boosting (ROC-AUC = 0.950)

---

## Instalación y Reproducibilidad

### Requisitos
- Python 3.10+
- Jupyter Notebook / JupyterLab

### Instalación de dependencias

```bash
pip install -r requirements.txt
```

### Dependencias (`requirements.txt`)
```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
joblib>=1.2.0
nbformat>=5.7.0
```

### Ejecución

Ejecutar los notebooks **en orden**:
```bash
jupyter notebook notebooks/01_exploratory_analysis.ipynb
jupyter notebook notebooks/02_supervised_modeling.ipynb
jupyter notebook notebooks/03_model_evaluation.ipynb
jupyter notebook notebooks/04_hyperparameter_optimization.ipynb
jupyter notebook notebooks/05_final_analysis.ipynb
```

O ejecutar directamente los scripts de `src/`:
```python
from src.data_preprocessing import full_preprocessing_pipeline
data = full_preprocessing_pipeline('data/bank-additional-full.csv')
```

### Reproducibilidad
- Todas las funciones usan `random_state=42`
- División train/test estratificada con semilla fija
- Los modelos entrenados se encuentran serializados en `models/trained_models/`

---

## Autores

Equipo — SCY1101 Programación para la Ciencia de Datos  
Evaluación Parcial N°2 — 2025
