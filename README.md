# ¿Se puede predecir la aprobación histórica de un préstamo?

Comparé una regresión logística, un árbol de decisión y un random forest para reproducir las decisiones registradas en 45.000 solicitudes. Elegí el **árbol de decisión**: en la prueba final identificó el **81,6 % de las aprobaciones** y el **93,6 % de los rechazos**. El proyecto combina análisis y modelado en Python con un prototipo de visualización en R Shiny, todavía en desarrollo.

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
| Antecedentes (`Previous Loan`) | Ninguno de los 22.858 registros originales con valor `Yes` figura como aprobado. Esta separación motivó una comparación específica con y sin la variable. |

> **Espacio para gráfico:** distribución de clases y proporción de aprobaciones según `Previous Loan`.

## Diseño del experimento

1. **Separación de datos.** Dividí las solicitudes de forma estratificada en entrenamiento (64 %), validación (16 %) y prueba (20 %), con semilla 2. Usé validación para comparar modelos y umbrales, y reservé prueba para evaluar la elección final.
2. **Preparación.** Dentro de cada *pipeline*, estandaricé las variables numéricas, apliqué *one-hot encoding* a género, educación, vivienda y finalidad, y codifiqué `Previous Loan` como indicador binario. Incorporé `Interest Burden = Loan Amount × Loan interest Rate / Person Income` para relacionar monto, tasa e ingreso en una sola variable. La misma transformación se utiliza al entrenar y al predecir.
3. **Ajuste.** Con `GridSearchCV` y validación cruzada de diez particiones sobre entrenamiento, comparé regularización en la regresión logística, profundidad y tamaño mínimo de hoja en los árboles, y número de árboles en el bosque. Usé ROC AUC para comparar la capacidad de ordenar las solicitudes antes de fijar un umbral.
4. **Elección del umbral.** Para cada modelo seleccioné en validación el umbral con mayor **especificidad** entre los que lograban **recall de aprobaciones superior a 0,80**. La hipótesis del ejercicio es que interesa limitar las aprobaciones que contradicen un rechazo histórico, pero seguir reconociendo al menos cuatro de cada cinco aprobaciones. El mínimo es exploratorio; el dataset no permite asignar un costo financiero a esos errores.

## Comparación y elección del modelo

Resultados aproximados en **validación**, con un umbral elegido para cada modelo. La comparación por umbral y las métricas de entrenamiento están en `best_tresh_score_final`, en [`modelado.qmd`](modelado.qmd).

| Modelo | Recall de aprobaciones | Especificidad | Lectura |
| --- | ---: | ---: | --- |
| Regresión logística | ≈80 % | ≈91 % | Referencia lineal. Bajar el umbral respecto de 0,5 permitió alcanzar el recall buscado. |
| Árbol de decisión | 80,1 % | ≈94 % | Su recall pasó de aproximadamente 83 % en entrenamiento a 80,1 % en validación. |
| Random forest | ≈80 % | ≈96 % | Mayor especificidad en validación, con recall y especificidad del 100 % en entrenamiento. |

**¿Por qué elegí el árbol si el bosque reconoció más rechazos?** Con un recall de validación casi idéntico, el bosque identificó unos dos rechazos más por cada 100. Acepté esa diferencia porque prioricé la menor caída del recall entre entrenamiento y validación: unos **2,9 puntos porcentuales** en el árbol frente a **20 puntos** en el bosque. Esta fue una preferencia al seleccionar el modelo; la comparación en validación favorece al bosque si solo se considera la especificidad.

> **Espacio para gráfico:** comparación de modelos con el umbral por defecto y el seleccionado.
>
> **Espacio para gráfico:** curvas ROC o matrices de confusión en validación, indicando el umbral de cada modelo.

## Evaluación final en prueba

Apliqué el árbol guardado en [`modelo.joblib`](modelo.joblib) con su umbral de **0,3636** (redondeado) a las **8.999 solicitudes** de prueba. El **ROC AUC fue 0,966**.

- [ ] Agregar aquí la matriz de confusión del árbol de decisión en el conjunto de prueba, usando el umbral final.

## ¿Cuánto depende el resultado de `Previous Loan`?

Examiné la pregunta de dos maneras:

- **Importancia por permutación en el random forest.** Al mezclar `Previous Loan` en validación, el ROC AUC cayó unos **0,27 puntos** en promedio en diez repeticiones. Para `Loan interest Rate` y `Loan percentage`, la caída fue de unos **0,03** en cada caso. Esto mide la dependencia del bosque respecto de esas variables, no su efecto causal ni la importancia exacta que les asigna el árbol elegido.
- **Reentrenamiento del árbol sin `Previous Loan`.** Conservé las demás variables, incluida `Interest Burden`. Con el umbral por defecto obtuve aproximadamente **97 % de especificidad y 64 % de recall**. Al exigir de nuevo un recall superior al 80 %, la mejor especificidad quedó en torno al **83 %**, frente al **94 %** con `Previous Loan`. A un recall comparable, quitarla supone clasificar como aprobados unos once rechazos históricos más por cada cien.

**Decisión y limitación:** mantuve `Previous Loan` en el modelo educativo y documenté el resultado sin ella. Su significado exacto y el momento en que se registra no están verificados. Tampoco está claro si la tasa de interés ya se conoce al decidir la aprobación; esa incertidumbre afecta también a `Interest Burden`, que depende de la tasa. La capacidad predictiva observada no resuelve estas dudas sobre la procedencia de los datos.

> **Espacio para gráfico:** importancia por permutación del bosque y comparación del árbol con y sin `Previous Loan`.

## Estructura del proyecto

```text
data/
├── bronce/
│   ├── loan_data_new.csv       # Fuente utilizada en este análisis
│   ├── application_record.csv  # Archivo adicional, no utilizado en el modelo
│   └── credit_record.csv       # Archivo adicional, no utilizado en el modelo
├── silver/clean_loan.csv       # Datos tras la preparación
└── gold/test_data.csv          # Solicitudes de prueba con su clase histórica
prepocess_data.qmd              # Exploración y preparación
feature_engineering.py          # Transformación compartida para Interest Burden
modelado.qmd                    # Entrenamiento, umbrales, evaluación y sensibilidad
modelo.joblib                   # Pipeline del árbol y umbral seleccionado
despliegue.R                    # Prototipo de la app Shiny
README.md
```

## Tecnologías y reproducción

- **Python:** Polars, pandas, NumPy y PyArrow para datos; scikit-learn para preprocesamiento, modelos y métricas; Matplotlib, seaborn y plotnine para visualización; joblib para guardar el pipeline y el umbral.
- **Quarto y Jupyter:** documentos ejecutables que combinan el análisis en Python con su interpretación.
- **R:** Shiny y bslib para la interfaz; reticulate para cargar el modelo de Python. El prototipo también carga tidyverse, ggplot2, plotly y DT.

Para reproducir el análisis desde la raíz del repositorio, con Quarto y un entorno Python activo:

```bash
python -m pip install polars pandas numpy pyarrow scikit-learn matplotlib seaborn plotnine joblib jupyter
export QUARTO_PYTHON="$(command -v python)"
quarto render prepocess_data.qmd
quarto render modelado.qmd
```

El primer documento genera `data/silver/clean_loan.csv`. El segundo vuelve a entrenar los modelos y escribe `modelo.joblib` y `data/gold/test_data.csv`; la búsqueda del random forest es la parte más costosa. Para consultar el código y los resultados resumidos aquí no es necesario reentrenar.

**Estado de la app:** [`despliegue.R`](despliegue.R) es un prototipo local que carga el modelo y los datos de prueba. La interacción con el umbral y la pestaña de predicciones individuales siguen en desarrollo; la ruta del entorno Python en `use_virtualenv()` es local.
