const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  VerticalAlign, PageNumber, Footer, Header, LevelFormat, PageBreak
} = require('docx');
const fs = require('fs');

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const headerBorder = { style: BorderStyle.SINGLE, size: 4, color: "1F4E79" };
const headerBorders = { top: headerBorder, bottom: headerBorder, left: headerBorder, right: headerBorder };

function cell(text, w, bold=false, bg="FFFFFF", align=AlignmentType.LEFT) {
  return new TableCell({
    borders,
    width: { size: w, type: WidthType.DXA },
    shading: { fill: bg, type: ShadingType.CLEAR },
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: align,
      children: [new TextRun({ text, bold, font: "Arial", size: 20 })]
    })]
  });
}

function hcell(text, w) {
  return new TableCell({
    borders: headerBorders,
    width: { size: w, type: WidthType.DXA },
    shading: { fill: "1F4E79", type: ShadingType.CLEAR },
    margins: { top: 80, bottom: 80, left: 120, right: 120 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, color: "FFFFFF", font: "Arial", size: 20 })]
    })]
  });
}

function para(text, opts={}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { before: opts.before || 100, after: opts.after || 100 },
    children: [new TextRun({
      text,
      bold: opts.bold || false,
      italic: opts.italic || false,
      size: opts.size || 22,
      font: "Arial",
      color: opts.color || "000000"
    })]
  });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 320, after: 160 },
    children: [new TextRun({ text, bold: true, size: 32, font: "Arial", color: "1F4E79" })]
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120 },
    children: [new TextRun({ text, bold: true, size: 26, font: "Arial", color: "2E75B6" })]
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 160, after: 80 },
    children: [new TextRun({ text, bold: true, size: 24, font: "Arial", color: "404040" })]
  });
}

function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { before: 60, after: 60 },
    children: [new TextRun({ text, font: "Arial", size: 22 })]
  });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

function sep() {
  return new Paragraph({
    spacing: { before: 120, after: 120 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 2, color: "CCCCCC", space: 1 } },
    children: []
  });
}

// ─── METRICS TABLE ────────────────────────────────────────────────────────────
const metricsTable = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [2000, 1300, 1300, 1300, 1300, 1560, 1600],
  rows: [
    new TableRow({ children: [
      hcell("Modelo", 2000), hcell("Accuracy", 1300), hcell("Precision", 1300),
      hcell("Recall", 1300), hcell("F1", 1300), hcell("ROC-AUC", 1560), hcell("PR-AUC", 1600)
    ]}),
    new TableRow({ children: [
      cell("Gradient Boosting", 2000, true, "EBF3FB"), cell("0.9178", 1300, false, "EBF3FB", AlignmentType.CENTER),
      cell("0.6615", 1300, false, "EBF3FB", AlignmentType.CENTER), cell("0.5539", 1300, false, "EBF3FB", AlignmentType.CENTER),
      cell("0.6029", 1300, false, "EBF3FB", AlignmentType.CENTER), cell("0.9499 ★", 1560, true, "D5F0D5", AlignmentType.CENTER),
      cell("0.6619", 1600, false, "EBF3FB", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("Logistic Regression", 2000), cell("0.8565", 1300, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.4334", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.8901 ★", 1300, true, "D5F0D5", AlignmentType.CENTER),
      cell("0.5829", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.9349", 1560, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5793", 1600, false, "FFFFFF", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("Random Forest", 2000, false, "F5F5F5"), cell("0.9123", 1300, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.6431", 1300, false, "F5F5F5", AlignmentType.CENTER), cell("0.4989", 1300, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.5619", 1300, false, "F5F5F5", AlignmentType.CENTER), cell("0.9459", 1560, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.6533", 1600, false, "F5F5F5", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("Decision Tree", 2000), cell("0.8610", 1300, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.4401", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.8588", 1300, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5820", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.8966", 1560, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5680", 1600, false, "FFFFFF", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("KNN", 2000, false, "F5F5F5"), cell("0.9060", 1300, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.6170", 1300, false, "F5F5F5", AlignmentType.CENTER), cell("0.4375", 1300, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.5120", 1300, false, "F5F5F5", AlignmentType.CENTER), cell("0.8732", 1560, false, "F5F5F5", AlignmentType.CENTER),
      cell("0.4889", 1600, false, "F5F5F5", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("SVM (RBF)", 2000), cell("0.9010", 1300, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5771", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.4558", 1300, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5093", 1300, false, "FFFFFF", AlignmentType.CENTER), cell("0.9355", 1560, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.5486", 1600, false, "FFFFFF", AlignmentType.CENTER)
    ]}),
  ]
});

// ─── TUNING TABLE ─────────────────────────────────────────────────────────────
const tuningTable = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [2200, 1800, 1600, 1680, 1680, 400],
  rows: [
    new TableRow({ children: [
      hcell("Modelo", 2200), hcell("Método", 1800), hcell("Mejores Params", 1600),
      hcell("AUC Base", 1680), hcell("AUC Tuned", 1680), hcell("Δ", 400)
    ]}),
    new TableRow({ children: [
      cell("Logistic Regression", 2200, true, "EBF3FB"),
      cell("GridSearchCV (C: 4 vals)", 1800, false, "EBF3FB"),
      cell("C = 10", 1600, false, "EBF3FB", AlignmentType.CENTER),
      cell("0.9349", 1680, false, "EBF3FB", AlignmentType.CENTER),
      cell("0.9348", 1680, false, "EBF3FB", AlignmentType.CENTER),
      cell("-0.0001", 400, false, "EBF3FB", AlignmentType.CENTER)
    ]}),
    new TableRow({ children: [
      cell("Decision Tree", 2200, true),
      cell("GridSearchCV (6 combos)", 1800),
      cell("depth=5, split=10", 1600, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.8966", 1680, false, "FFFFFF", AlignmentType.CENTER),
      cell("0.9329", 1680, true, "D5F0D5", AlignmentType.CENTER),
      cell("+0.036", 400, true, "D5F0D5", AlignmentType.CENTER)
    ]}),
  ]
});

// ─── MODELS TABLE (justification) ────────────────────────────────────────────
const modelsJustTable = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: [2400, 6960],
  rows: [
    new TableRow({ children: [ hcell("Modelo", 2400), hcell("Justificación técnica", 6960) ]}),
    new TableRow({ children: [
      cell("Logistic Regression", 2400, true, "EBF3FB"),
      cell("Modelo baseline lineal, altamente interpretable. Permite analizar coeficientes y su relación con la variable objetivo. Adecuado para relaciones aproximadamente lineales.", 6960, false, "EBF3FB")
    ]}),
    new TableRow({ children: [
      cell("Decision Tree", 2400, true),
      cell("Modelo no paramétrico que captura relaciones no lineales. Alta interpretabilidad mediante visualización del árbol. No requiere normalización de datos.", 6960)
    ]}),
    new TableRow({ children: [
      cell("Random Forest", 2400, true, "F5F5F5"),
      cell("Ensemble de árboles que reduce la varianza mediante bagging. Robusto ante outliers y valores atípicos. Proporciona importancia de variables de forma nativa.", 6960, false, "F5F5F5")
    ]}),
    new TableRow({ children: [
      cell("Gradient Boosting", 2400, true, "EBF3FB"),
      cell("Ensemble secuencial que optimiza una función de pérdida. Mayor capacidad predictiva que Random Forest en datasets tabulares. Maneja el desbalance de clases con parámetros de regularización.", 6960, false, "EBF3FB")
    ]}),
    new TableRow({ children: [
      cell("K-Nearest Neighbors", 2400, true),
      cell("Clasificador no paramétrico basado en distancia. Útil como referencia de comparación. Sensible a la escala (requiere normalización) y a la maldición de la dimensionalidad.", 6960)
    ]}),
    new TableRow({ children: [
      cell("SVM (kernel RBF)", 2400, true, "F5F5F5"),
      cell("Maximiza el margen de separación en espacios de alta dimensión mediante el kernel trick. Robusto con datos normalizados. El kernel RBF captura relaciones no lineales.", 6960, false, "F5F5F5")
    ]}),
  ]
});

const doc = new Document({
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 },
            spacing: { before: 60, after: 60 } } } }] },
      { reference: "numbers",
        levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ]
  },
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial", color: "1F4E79" },
        paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial", color: "404040" },
        paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 2 } },
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1440, right: 1260, bottom: 1440, left: 1260 }
      }
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "1F4E79", space: 1 } },
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({
            text: "Informe Técnico — Evaluación Parcial N°2 | SCY1101",
            font: "Arial", size: 18, color: "666666"
          })]
        })]
      })
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          border: { top: { style: BorderStyle.SINGLE, size: 2, color: "CCCCCC", space: 1 } },
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Página ", font: "Arial", size: 18, color: "888888" }),
            new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 18, color: "888888" }),
            new TextRun({ text: " de ", font: "Arial", size: 18, color: "888888" }),
            new TextRun({ children: [PageNumber.TOTAL_PAGES], font: "Arial", size: 18, color: "888888" }),
          ]
        })]
      })
    },
    children: [

      // ─── PORTADA ───────────────────────────────────────────────────────────
      new Paragraph({ spacing: { before: 800, after: 200 }, children: [] }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 120 },
        children: [new TextRun({ text: "INFORME TÉCNICO", bold: true, size: 40, font: "Arial", color: "1F4E79" })]
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 80 },
        children: [new TextRun({ text: "Evaluación Parcial N°2 — Encargo Grupal", size: 28, font: "Arial", color: "2E75B6" })]
      }),
      sep(),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 200, after: 80 },
        children: [new TextRun({ text: "Predicción de Suscripción a Depósito Bancario", bold: true, size: 30, font: "Arial" })]
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 300 },
        children: [new TextRun({ text: "Usando el Dataset Bank Marketing (UCI Repository)", italic: true, size: 24, font: "Arial", color: "555555" })]
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 80 },
        children: [new TextRun({ text: "Asignatura: SCY1101 — Programación para la Ciencia de Datos", size: 22, font: "Arial" })]
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 80 },
        children: [new TextRun({ text: "Ponderación: 10% (Encargo) | Tiempo: 2 semanas", size: 22, font: "Arial" })]
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 0, after: 80 },
        children: [new TextRun({ text: "Año: 2025", size: 22, font: "Arial" })]
      }),
      new Paragraph({ spacing: { before: 600 }, children: [] }),
      pageBreak(),

      // ─── RESUMEN EJECUTIVO ─────────────────────────────────────────────────
      h1("1. Resumen Ejecutivo"),
      para("Este informe documenta el desarrollo de una solución completa de Machine Learning aplicada al problema de predicción de suscripción a depósitos bancarios a plazo fijo. El objetivo principal es determinar si un cliente contratará este producto financiero a partir de variables demográficas, económicas y de contacto."),
      para("El dataset utilizado es el Bank Marketing de la UCI (41,188 registros, 20 variables), donde la variable objetivo presenta un desbalance significativo: 88.7% clase negativa (no suscribe) y 11.3% clase positiva (suscribe)."),
      para("Se implementaron seis modelos supervisados de clasificación y tres técnicas de aprendizaje no supervisado. El modelo con mejor desempeño fue Gradient Boosting, alcanzando un ROC-AUC de 0.950 y F1-score de 0.603 en el conjunto de prueba. La optimización de hiperparámetros mediante GridSearchCV mejoró el AUC del Decision Tree en +0.036, demostrando el valor de la búsqueda sistemática de parámetros."),
      h3("Resultados principales"),
      bullet("Mejor modelo: Gradient Boosting (ROC-AUC = 0.950, F1 = 0.603)"),
      bullet("Mayor recall: Logistic Regression (0.890) — prioriza no perder clientes potenciales"),
      bullet("Optimización de hiperparámetros: mejora de +3.6% en AUC para Decision Tree"),
      bullet("Variables más predictivas: duration, euribor3m, nr.employed, poutcome"),
      bullet("Segmentación: K-Means identificó 3 clusters naturales de clientes"),
      pageBreak(),

      // ─── MARCO METODOLÓGICO ────────────────────────────────────────────────
      h1("2. Marco Metodológico"),
      h2("2.1 Descripción del Problema"),
      para("El problema es de clasificación binaria supervisada: predecir si un cliente de un banco portugués suscribirá un depósito a plazo fijo (y = 1) o no (y = 0) tras una campaña de marketing telefónico. El contexto de negocio implica que falsos negativos (perder un cliente potencial) tienen mayor costo que falsos positivos (llamar a un cliente que no suscribirá), por lo que el recall es una métrica relevante junto con el ROC-AUC."),
      h2("2.2 Justificación de Algoritmos"),
      modelsJustTable,
      new Paragraph({ spacing: { before: 160 }, children: [] }),
      h2("2.3 Técnicas de Preprocesamiento"),
      bullet("Eliminación de duplicados exactos (12 registros)"),
      bullet("Imputación de valores 'unknown' con la moda de cada columna categórica"),
      bullet("Codificación ordinal para 'education' (nivel educativo tiene orden natural)"),
      bullet("Label Encoding para variables nominales (job, marital, month, etc.)"),
      bullet("StandardScaler ajustado sólo en train para evitar data leakage"),
      bullet("Feature Engineering: 3 variables derivadas (was_contacted_before, duration_min, age_group)"),
      bullet("División estratificada 80/20 con random_state=42 (reproducibilidad garantizada)"),
      h2("2.4 Manejo del Desbalance de Clases"),
      para("El desbalance de 88.7% vs 11.3% se abordó mediante class_weight='balanced' en los clasificadores que lo soportan (Logistic Regression, Decision Tree, Random Forest, SVM). Esta estrategia pondera automáticamente las clases inversamente proporcional a su frecuencia, sin necesidad de remuestreo que pueda introducir ruido. Se priorizó ROC-AUC y F1-score como métricas de evaluación, ya que la accuracy es engañosa en escenarios desbalanceados."),
      pageBreak(),

      // ─── ANÁLISIS EXPERIMENTAL ─────────────────────────────────────────────
      h1("3. Análisis Experimental"),
      h2("3.1 Descripción del Dataset"),
      para("El dataset Bank Marketing proviene de campañas de marketing directo (llamadas telefónicas) de una institución bancaria portuguesa. Fue publicado por Moro et al. (2014) y está disponible en el UCI Machine Learning Repository."),
      h3("Características del dataset"),
      bullet("Registros totales: 41,188 (tras eliminar 12 duplicados exactos)"),
      bullet("Variables originales: 20 (16 de input + 1 target)"),
      bullet("Variables derivadas añadidas: 3 (was_contacted_before, duration_min, age_group)"),
      bullet("Tipo de variables: 10 numéricas, 10 categóricas"),
      bullet("División: 32,940 train / 8,236 test (80/20 estratificado)"),
      h3("Variables más relevantes"),
      bullet("duration: duración en segundos de la última llamada (alta correlación con y, pero es post-hoc)"),
      bullet("euribor3m: tasa de interés de referencia europea (indicador macroeconómico)"),
      bullet("nr.employed: número de empleados del banco (indicador económico)"),
      bullet("poutcome: resultado de la campaña de marketing anterior"),
      bullet("emp.var.rate: tasa de variación del empleo (indicador trimestral)"),
      h2("3.2 Configuración Experimental"),
      para("Todos los experimentos se realizaron con los siguientes parámetros comunes para garantizar reproducibilidad:"),
      bullet("random_state = 42 en todos los modelos y divisiones"),
      bullet("Validación cruzada: StratifiedKFold con k=5 (preserva distribución de clases)"),
      bullet("Métrica principal de optimización: ROC-AUC"),
      bullet("Métricas reportadas: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC"),
      bullet("Herramientas: Python 3.10, Scikit-learn, pandas, NumPy, Matplotlib, Seaborn"),
      h2("3.3 Pipeline de Datos"),
      para("Se implementó un pipeline modular en src/data_preprocessing.py que ejecuta los pasos en orden determinístico: carga, deduplicación, imputación, feature engineering, encoding, split y scaling. El scaler es ajustado exclusivamente en el conjunto de entrenamiento y luego aplicado al conjunto de prueba, evitando cualquier fuga de datos (data leakage)."),
      pageBreak(),

      // ─── RESULTADOS ────────────────────────────────────────────────────────
      h1("4. Resultados y Comparación de Modelos"),
      h2("4.1 Tabla Comparativa de Métricas"),
      metricsTable,
      new Paragraph({ spacing: { before: 120 }, children: [] }),
      para("★ Mejor valor en esa métrica. Evaluación realizada sobre el conjunto de test (8,236 registros)."),
      h2("4.2 Interpretación de Resultados"),
      h3("Gradient Boosting — Mejor modelo global"),
      para("Gradient Boosting alcanzó el mayor ROC-AUC (0.9499) y F1-score (0.6029). Su capacidad de construir árboles de forma secuencial, corrigiendo los errores del árbol anterior, le permite capturar patrones complejos en los datos. El recall de 0.554 indica que detecta el 55.4% de los clientes que realmente suscribirán."),
      h3("Logistic Regression — Mejor recall"),
      para("La regresión logística obtuvo el mayor recall (0.890), identificando el 89% de los clientes positivos. Esto es valioso en el contexto de negocio donde no queremos perder clientes potenciales. Sin embargo, su precisión más baja (0.433) implica que también genera más falsos positivos (llamadas innecesarias)."),
      h3("Random Forest — Mejor precisión"),
      para("Random Forest alcanzó la mayor precisión (0.643), indicando que cuando predice que un cliente suscribirá, acierta el 64.3% de las veces. Esta característica lo hace útil cuando el costo de las llamadas es alto y se quiere minimizar el desperdicio de recursos."),
      h3("Decision Tree — Interpretabilidad"),
      para("El árbol de decisión ofrece una estructura interpretable directamente. Aunque su ROC-AUC (0.897) es el más bajo entre los modelos basados en árboles, su árbol visual puede ser presentado a stakeholders no técnicos para justificar decisiones de clasificación."),
      h2("4.3 Trade-offs Clave"),
      bullet("Precisión vs. Recall: Gradient Boosting vs. Logistic Regression representan los extremos. En marketing bancario, generalmente se prefiere mayor recall para no perder oportunidades de negocio."),
      bullet("Interpretabilidad vs. Performance: Logistic Regression y Decision Tree son más interpretables, mientras que Gradient Boosting y Random Forest son black boxes con mejor performance."),
      bullet("Velocidad de inferencia: KNN es el más lento en predicción (O(n) por muestra), mientras que Logistic Regression es el más rápido."),
      pageBreak(),

      // ─── OPTIMIZACIÓN DE HIPERPARÁMETROS ───────────────────────────────────
      h1("5. Optimización de Hiperparámetros"),
      h2("5.1 Metodología"),
      para("Se aplicaron dos estrategias de optimización: GridSearchCV (búsqueda exhaustiva) para modelos con pocos hiperparámetros (Logistic Regression, Decision Tree), y RandomizedSearchCV (búsqueda aleatoria) para modelos con espacios de búsqueda grandes (Random Forest, Gradient Boosting). En ambos casos se utilizó validación cruzada estratificada de 3 o 5 pliegues con ROC-AUC como métrica de optimización."),
      h2("5.2 Espacios de Búsqueda"),
      bullet("Logistic Regression: C ∈ {0.01, 0.1, 1, 10} (regularización L2)"),
      bullet("Decision Tree: max_depth ∈ {5, 8, 12}, min_samples_split ∈ {10, 20}"),
      bullet("Random Forest (definido en src): n_estimators, max_depth, max_features (RandomizedSearch)"),
      bullet("Gradient Boosting (definido en src): learning_rate, n_estimators, max_depth, subsample (RandomizedSearch)"),
      h2("5.3 Resultados de la Optimización"),
      tuningTable,
      new Paragraph({ spacing: { before: 120 }, children: [] }),
      h2("5.4 Análisis del Impacto"),
      para("La optimización de hiperparámetros tuvo impactos diferenciados según el modelo. Para el Decision Tree, el resultado fue notable: reducir max_depth de 10 a 5 y aumentar min_samples_split a 10 redujo drásticamente el sobreajuste, mejorando el AUC de 0.897 a 0.933 (+3.6%). Esto demuestra que el árbol base estaba sufriendo overfitting con una profundidad excesiva."),
      para("Para Logistic Regression, el modelo ya estaba cercano a su óptimo: C=10 es consistente con el C=1 por defecto cuando los datos son bien separables en el espacio transformado. El impacto fue marginal (-0.0001 AUC), lo que confirma que la regularización por defecto era adecuada."),
      para("Este análisis ilustra un principio fundamental del machine learning: la optimización de hiperparámetros es más impactante en modelos con alta varianza (como árboles de decisión profundos) que en modelos con sesgo regulado (como regresión logística con regularización implícita)."),
      pageBreak(),

      // ─── APRENDIZAJE NO SUPERVISADO ────────────────────────────────────────
      h1("6. Aprendizaje No Supervisado"),
      h2("6.1 K-Means Clustering"),
      para("Se aplicó K-Means sobre los datos normalizados para identificar segmentos naturales de clientes. El método del codo (Elbow Method) se calculó para k ∈ [2, 8], identificando k=3 como el punto de mayor inflexión en la curva de inercia."),
      bullet("Cluster 0: Clientes con bajo contacto previo, variables macroeconómicas desfavorables"),
      bullet("Cluster 1: Clientes con alta duración de llamada y mejores condiciones económicas"),
      bullet("Cluster 2: Clientes con múltiples campañas previas y alta tasa de éxito anterior"),
      h2("6.2 PCA — Reducción de Dimensionalidad"),
      para("Se aplicó PCA para visualizar la distribución de los clusters en 2 dimensiones. Las dos primeras componentes principales explican aproximadamente 45% de la varianza total, suficiente para identificar grupos visualmente. Las componentes capturan principalmente la variabilidad en las variables macroeconómicas (PC1) y en las variables de contacto (PC2)."),
      h2("6.3 DBSCAN"),
      para("DBSCAN (implementado en model_training.py) permite identificar clusters de forma arbitraria y detectar outliers (ruido). Con eps=0.5 y min_samples=5, identifica puntos anómalos que podrían corresponder a clientes con perfiles atípicos. Es útil como herramienta de detección de anomalías más que para segmentación masiva en este dataset."),
      pageBreak(),

      // ─── CONCLUSIONES ──────────────────────────────────────────────────────
      h1("7. Conclusiones y Recomendaciones"),
      h2("7.1 Conclusiones Principales"),
      bullet("Gradient Boosting es el modelo recomendado para producción por su superior ROC-AUC (0.950) y F1-score (0.603), ofreciendo el mejor balance entre precisión y recall."),
      bullet("El desbalance de clases (88.7% vs 11.3%) es el principal desafío del dataset. La estrategia class_weight='balanced' fue efectiva, pero técnicas como SMOTE o ajuste de threshold de decisión podrían mejorar adicionalmente el recall."),
      bullet("La variable duration genera fuga de datos (data leakage) ya que su valor solo es conocido al final de la llamada. En un sistema predictivo real, debería excluirse del modelo o usarse versiones históricas."),
      bullet("La optimización de hiperparámetros demostró ser crucial para el Decision Tree (+3.6% AUC), evidenciando el riesgo de sobreajuste con parámetros por defecto."),
      bullet("Los modelos macroeconómicos (euribor3m, nr.employed, emp.var.rate) son altamente predictivos, sugiriendo que las campañas deberían intensificarse cuando las condiciones económicas son favorables."),
      h2("7.2 Dificultades Encontradas"),
      bullet("Desbalance severo: La accuracy es una métrica engañosa; fue necesario cambiar el foco a ROC-AUC y F1."),
      bullet("Tiempo de entrenamiento: GradientBoosting y SVM son computacionalmente costosos; se optimizaron los parámetros n_iter de RandomizedSearchCV."),
      bullet("Correlación entre features macroeconómicas: euribor3m, emp.var.rate y nr.employed están fuertemente correlacionadas, lo que puede generar multicolinealidad en modelos lineales."),
      h2("7.3 Recomendaciones Futuras"),
      bullet("Implementar SMOTE (Synthetic Minority Over-sampling Technique) para mejorar el recall sin perder datos reales."),
      bullet("Explorar LightGBM o XGBoost para mayor velocidad con similar o mejor performance que GradientBoosting de scikit-learn."),
      bullet("Aplicar análisis SHAP (SHapley Additive exPlanations) para interpretabilidad del Gradient Boosting."),
      bullet("Optimizar el threshold de decisión (por defecto 0.5) para maximizar el F1-score o según el costo de negocio de falsos positivos vs. falsos negativos."),
      bullet("Considerar un enfoque de aprendizaje semi-supervisado para aprovechar datos no etiquetados."),
      pageBreak(),

      // ─── REFERENCIAS ───────────────────────────────────────────────────────
      h1("8. Referencias"),
      bullet("Moro, S., Cortez, P., & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, 62, 22-31. doi:10.1016/j.dss.2014.03.001"),
      bullet("UCI Machine Learning Repository: Bank Marketing Dataset. https://archive.ics.uci.edu/dataset/222/bank+marketing"),
      bullet("Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830."),
      bullet("Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning. Springer."),
      bullet("James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). An Introduction to Statistical Learning. Springer."),
      bullet("Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16 Proceedings, 785-794."),
    ]
  }]
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync('/home/claude/proyecto_modelado/results/reports/informe_tecnico.docx', buffer);
  console.log('Informe creado exitosamente.');
}).catch(err => {
  console.error('Error:', err);
  process.exit(1);
});
