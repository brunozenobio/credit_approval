# ¿Se puede predecir la aprobación histórica de un préstamo?

Comparé una regresión logística, un árbol de decisión y XGBoost para reproducir las decisiones registradas en 45.000 solicitudes. Elegí el **árbol de decisión**: en la prueba final identificó el **81,6 % de las aprobaciones** y el **93,6 % de los rechazos**. El proyecto combina análisis y modelado en Python con un prototipo de visualización en R Shiny, todavía en desarrollo.

La pregunta es qué solicitudes **figuran como aprobadas**, no quién pagará un préstamo. Los datos no incluyen los pagos posteriores y el proyecto tiene fines educativos.

## Datos y exploración

Utilicé el [Loan Approval Dataset de Kaggle](https://www.kaggle.com/datasets/muhammadmusharraf444/loan-approval-dataset/data). Según el [repositorio del autor](https://github.com/Muhammad-Musharraf/Loan-Approved-Prediction-ML-Project), `Loan Status = 1` indica aprobación y `0`, rechazo. El archivo original contiene **10.000 aprobaciones y 35.000 rechazos**. Predecir siempre «rechazo» acertaría en casi el 78 % de los casos sin identificar una sola aprobación; por eso la exactitud global no fue mi criterio de selección.

En [`prepocess_data.qmd`](prepocess_data.qmd) revisé las variables por clase con gráficos de barras, histogramas, densidades y diagramas de caja, además de una matriz de correlación entre variables numéricas. Las principales decisiones fueron:

| Qué revisé | Qué encontré y qué decidí |
| --- | --- |
| Calidad de los registros | En el CSV original no hay campos vacíos ni filas idénticas. Excluí siete registros con edades de 100 años o más por considerarlos atípicos para este análisis. Quedaron 44.993 solicitudes. |
| Ingresos y monto solicitado | Usé `log1p` para visualizar la cola de ingresos. Conservé los ingresos y montos altos: un valor extremo por sí solo no bastaba para declararlo erróneo. El modelo utiliza el ingreso original. |
| Vivienda, finalidad y perfil personal | Comparé las proporciones de aprobación por situación habitacional, finalidad, género y educación. También examiné experiencia laboral, antigüedad del historial y puntaje crediticio. Las diferencias entre grupos son descriptivas. |
| Tasa y proporción préstamo/ingreso | Contrasté la distribución de `Loan percentage` con la del cociente calculado a partir del monto y el ingreso. Las distribuciones fueron similares y conservé la variable. |
| Antecedentes (`Previous Loan`) | Ninguno de los 22.858 registros originales con valor `Yes` figura como aprobado. Esta separación motivó el análisis de importancia y un experimento específico sobre el subgrupo con valor `No`. |

> **Espacio para gráfico:** distribución de clases y proporción de aprobaciones según `Previous Loan`.

## Diseño del experimento

1. **Separación de datos.** Dividí las solicitudes de forma estratificada en entrenamiento (64 %), validación (16 %) y prueba (20 %), con semilla 2. Usé validación para comparar modelos y umbrales, y reservé prueba para evaluar la elección final.
2. **Preparación.** Dentro de cada *pipeline*, estandaricé las variables numéricas, apliqué *one-hot encoding* a género, educación, vivienda y finalidad, y codifiqué `Previous Loan` como indicador binario. Incorporé `Interest Burden = Loan Amount × Loan interest Rate / Person Income` para relacionar monto, tasa e ingreso en una sola variable. La misma transformación se utiliza al entrenar y al predecir.
3. **Ajuste.** Con `RandomizedSearchCV` para la regresión logística y XGBoost, y `GridSearchCV` para el árbol de decisión, utilicé validación cruzada de diez particiones sobre entrenamiento. Comparé regularización en la regresión logística, profundidad y tamaño mínimo de hoja en el árbol de decisión, y número de árboles, profundidad, tasa de aprendizaje, muestreo y regularización en XGBoost. Usé ROC AUC para comparar la capacidad de ordenar las solicitudes antes de fijar un umbral.
4. **Elección del umbral.** Para cada modelo seleccioné en validación el umbral con mayor **especificidad** entre los que lograban **recall de aprobaciones superior a 0,80**. La hipótesis del ejercicio es que interesa limitar las aprobaciones que contradicen un rechazo histórico, pero seguir reconociendo al menos cuatro de cada cinco aprobaciones. El mínimo es exploratorio; el dataset no permite asignar un costo financiero a esos errores.

## Comparación y elección del modelo

Resultados aproximados en **validación**, con un umbral elegido para cada modelo. Las cifras de XGBoost corresponden al resumen de la ejecución reportada en [`modelado.qmd`](modelado.qmd). La comparación por umbral y las métricas de entrenamiento se calculan en `best_tresh_score_final`.

Al ejecutar el documento se genera `resultados/comparacion_modelos.csv` con las métricas y los umbrales de esa ejecución. Para cada modelo también se guardan sus mejores parámetros en JSON y los resultados completos de validación cruzada en CSV, incluyendo las configuraciones probadas, las puntuaciones por partición, su media, su desviación estándar y los tiempos de ajuste. Cada ejecución actualiza estos archivos.

| Modelo | Recall de aprobaciones | Especificidad | Lectura |
| --- | ---: | ---: | --- |
| Regresión logística | ≈80 % | ≈91 % | Referencia lineal. Bajar el umbral respecto de 0,5 permitió alcanzar el recall buscado. |
| Árbol de decisión | 80,2 % | ≈94 % | Su recall pasó de aproximadamente 83 % en entrenamiento a 80,2 % en validación. |
| XGBoost | ≈80 % | ≈96 % | Umbral reportado de ≈0,48; caídas de entrenamiento a validación de ≈11 puntos de recall y ≈3 de especificidad. |

**¿Por qué elegí el árbol si XGBoost reconoció más rechazos?** Según las métricas reportadas, con un recall de validación similar, XGBoost identificó unos dos rechazos más por cada 100. Acepté esa diferencia porque prioricé la menor caída del recall entre entrenamiento y validación: unos **3 puntos porcentuales** en el árbol frente a **11 puntos** en XGBoost. Esta fue una preferencia al seleccionar el modelo; la comparación en validación favorece a XGBoost si solo se considera la especificidad. Una menor brecha entre entrenamiento y validación, por sí sola, no demuestra una mejor generalización.

> **Espacio para gráfico:** comparación de modelos con el umbral por defecto y el seleccionado.
>
> **Espacio para gráfico:** curvas ROC o matrices de confusión en validación, indicando el umbral de cada modelo.

## Evaluación final en prueba

Apliqué el árbol guardado en [`modelo.joblib`](modelo.joblib) con su umbral de **0,3636** (redondeado) a las **8.999 solicitudes** de prueba. El **ROC AUC fue 0,966**.

- [ ] Agregar aquí la matriz de confusión del árbol de decisión en el conjunto de prueba, usando el umbral final.

## ¿Cuánto depende el resultado de `Previous Loan`?

Examiné la pregunta de dos maneras:

- **Importancia por permutación en el árbol de decisión elegido.** Al mezclar `Previous Loan` en las 7.199 solicitudes de validación, el ROC AUC cayó unos **0,36 puntos** en promedio en diez repeticiones. Para `Loan interest Rate`, `Person Income` y `Loan percentage`, las caídas fueron de aproximadamente **0,044**, **0,031** y **0,028**, respectivamente. Esto mide la dependencia del árbol respecto de esas variables, no su efecto causal.
- **Reentrenamiento en el subgrupo `Previous Loan = No`.** El experimento actual filtra entrenamiento y validación a ese subgrupo y elimina la columna, que allí es constante. Conserva las demás variables, incluida `Interest Burden`. Al cambiar también la población evaluada, sus métricas no aíslan el efecto de retirar la variable ni son directamente comparables con las del conjunto completo.

**Decisión y limitación:** mantuve `Previous Loan` en el modelo educativo y documenté el experimento sobre el subgrupo con valor `No`. Su significado exacto y el momento en que se registra no están verificados. Tampoco está claro si la tasa de interés ya se conoce al decidir la aprobación; esa incertidumbre afecta también a `Interest Burden`, que depende de la tasa. La capacidad predictiva observada no resuelve estas dudas sobre la procedencia de los datos.

> **Espacio para gráfico:** importancia por permutación del árbol elegido y evaluación del subgrupo `Previous Loan = No`.

## Estructura del proyecto

```text
data/
├── bronce/
│   ├── loan_data_new.csv       # Fuente utilizada en este análisis
│   ├── application_record.csv  # Archivo adicional, no utilizado en el modelo
│   └── credit_record.csv       # Archivo adicional, no utilizado en el modelo
├── silver/clean_loan.csv       # Datos tras la preparación
└── gold/test_data.csv          # Solicitudes de prueba con su clase histórica
resultados/                    # Generado al ejecutar modelado.qmd
├── *_parametros.json          # Mejores parámetros de cada uno de los tres modelos
├── *_validacion_cruzada.csv   # Resultados de las configuraciones probadas por modelo
└── comparacion_modelos.csv    # Umbrales y métricas de entrenamiento y validación
prepocess_data.qmd              # Exploración y preparación
feature_engineering.py          # Transformación compartida para Interest Burden
modelado.qmd                    # Entrenamiento, umbrales, evaluación y sensibilidad
modelo.joblib                   # Pipeline del árbol y umbral seleccionado
despliegue.R                    # Prototipo de la app Shiny
README.md
```

## Tecnologías y reproducción

- **Python:** Polars, pandas, NumPy y PyArrow para datos; scikit-learn para preprocesamiento, modelos y métricas; XGBoost para clasificación mediante árboles de boosting; Matplotlib, seaborn y plotnine para visualización; joblib para guardar el pipeline y el umbral.
- **Quarto y Jupyter:** documentos ejecutables que combinan el análisis en Python con su interpretación.
- **R:** Shiny y bslib para la interfaz; reticulate para cargar el modelo de Python. El prototipo también carga tidyverse, ggplot2, plotly y DT.

Para reproducir el análisis desde la raíz del repositorio, con Quarto y un entorno Python activo:

```bash
python -m pip install polars pandas numpy pyarrow scikit-learn xgboost matplotlib seaborn plotnine joblib jupyter
export QUARTO_PYTHON="$(command -v python)"
quarto render prepocess_data.qmd
quarto render modelado.qmd
```

El primer documento genera `data/silver/clean_loan.csv`. El segundo vuelve a entrenar los modelos, exporta los registros del experimento a `resultados/` y escribe `modelo.joblib` y `data/gold/test_data.csv`. Con la configuración actual, cada búsqueda aleatoria prueba diez combinaciones (el valor predeterminado de `n_iter`), con diez particiones por combinación. Para consultar el código y los resultados resumidos aquí no es necesario reentrenar.

**Estado de la app:** [`despliegue.R`](despliegue.R) es un prototipo local con un umbral interactivo para evaluar el modelo y un formulario para simular solicitudes con el umbral fijo de validación. La ruta del entorno Python en `use_virtualenv()` es local.
