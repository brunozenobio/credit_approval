# Predicción de aprobación de préstamos

Proyecto de clasificación desarrollado en Python para explorar si, a partir de características de una solicitud, es posible predecir la decisión de aprobación registrada en un conjunto de datos.

> **Uso educativo:** este proyecto es una demostración de análisis de datos y aprendizaje automático. No está diseñado para tomar decisiones crediticias reales. El modelo reproduce patrones de decisiones registradas; no predice directamente el incumplimiento de pago.

## Datos

Se utiliza el [Loan Approval Dataset de Kaggle](https://www.kaggle.com/datasets/muhammadmusharraf444/loan-approval-dataset/data). También se consultó el [repositorio del autor](https://github.com/Muhammad-Musharraf/Loan-Approved-Prediction-ML-Project), cuya documentación indica la interpretación de la variable objetivo. El archivo utilizado contiene **45.000 registros** y se encuentra en [`data/bronce/loan_data_new.csv`](data/bronce/loan_data_new.csv).

### Variables

| Variable | Descripción |
| --- | --- |
| `Age` | Edad de la persona solicitante. |
| `Gender` | Género de la persona solicitante. |
| `Education` | Nivel educativo. |
| `Person Income` | Ingresos de la persona solicitante. |
| `Employee Experience` | Años de experiencia laboral. |
| `Home Onwership` | Situación habitacional. |
| `Loan Amount` | Monto solicitado. |
| `Loan Intent` | Finalidad del préstamo. |
| `Loan interest Rate` | Tasa de interés asociada al préstamo. |
| `Loan percentage` | Proporción entre el monto del préstamo y los ingresos. |
| `Credit History` | Antigüedad del historial crediticio, presumiblemente en años. |
| `Credit Score` | Puntuación crediticia de la persona solicitante. |
| `Previous Loan` | Indicador de antecedentes crediticios; su significado exacto requiere verificación. |
| `Loan Status` | Variable objetivo: `0` = rechazado; `1` = aprobado, según el repositorio del autor. |

## Análisis y modelado

1. **Exploración de datos:** en [`prepocess_data.qmd`](prepocess_data.qmd) se revisan valores faltantes, duplicados, valores atípicos y distribuciones de las variables en relación con la clase objetivo.
2. **Preparación:** en [`modelado.qmd`](modelado.qmd), las variables numéricas se estandarizan y las categóricas se codifican con *one-hot encoding*. Las transformaciones forman parte de los pipelines de modelado.
3. **Comparación:** se entrenan una regresión logística, un árbol de decisión y un random forest, utilizando validación cruzada y ROC AUC para la búsqueda de hiperparámetros.
4. **Selección y evaluación:** se comparan modelos y umbrales en validación; el conjunto de prueba se reserva para la evaluación final.
5. **Interpretabilidad:** se utiliza importancia por permutación para observar cuánto disminuye el ROC AUC al alterar cada variable.

La división es estratificada: **64 % entrenamiento**, **16 % validación** y **20 % prueba**.

## Planteamiento de negocio y criterio de evaluación

La clase positiva es la solicitud registrada como **aprobada**. Los errores se interpretan en relación con esa decisión histórica:

| Error | Interpretación |
| --- | --- |
| **Falso positivo (FP)** | El modelo predice aprobación para una solicitud que figura como rechazada. |
| **Falso negativo (FN)** | El modelo predice rechazo para una solicitud que figura como aprobada. |

### Hipótesis sobre los costos de los errores

La importancia de cada error depende del negocio y de sus objetivos. Para este ejercicio se plantea una entidad que no tiene problemas de captación de clientes y que quiere priorizar la reducción de decisiones de aprobación que se apartan de los rechazos históricos.

Desde una perspectiva financiera, se considera que aprobar un préstamo a una persona que posteriormente incumple podría generar pérdidas, mientras que rechazar una solicitud de una persona que habría pagado podría representar una oportunidad perdida de obtener ingresos por intereses. Bajo determinadas condiciones, la entidad podría considerar más grave el primer caso y querer limitarlo, sin dejar de aprobar una proporción razonable de solicitudes.

**Estas son hipótesis de negocio, no resultados medidos con este dataset.** Una solicitud rechazada en el registro no implica que la persona hubiera incumplido, ni una aprobada garantiza que haya pagado. Por eso, un FP o un FN respecto de las decisiones históricas no equivale directamente a una pérdida financiera. Para cuantificar esos costos harían falta datos de pago, montos recuperados y otras condiciones del préstamo.

### Métricas y umbral

Como criterio exploratorio se busca **maximizar la especificidad** —la proporción de rechazos registrados que el modelo identifica correctamente—, manteniendo un **recall de la clase positiva superior a 0,80** —la proporción de aprobaciones registradas que el modelo identifica correctamente—. Si se optimizara solo la especificidad, rechazar todas las solicitudes daría el valor máximo, pero también dejaría de identificar todas las aprobaciones. El límite de recall se eligió de forma empírica como punto de partida, no como una regla de negocio validada.

ROC AUC resume la capacidad del modelo para ordenar las dos clases a través de distintos umbrales. Una vez seleccionado el modelo, el umbral se examina con recall y especificidad en validación y se evalúa en el conjunto de prueba.

## Limitaciones

- Un falso positivo indica desacuerdo con una decisión histórica de rechazo; **no demuestra que la persona hubiera incumplido el pago**. El dataset no permite calcular directamente las pérdidas económicas de esos errores.
- El significado exacto de `Previous Loan` necesita verificarse. Esta variable merece atención porque presenta una importancia elevada en el análisis.
- No está claro si `Loan interest Rate` se conoce antes de la decisión de aprobación. Si se determina después, su uso podría introducir fuga de información.
- La importancia por permutación describe cuánto cambia una métrica al alterar una variable; **no demuestra causalidad** ni indica por sí sola la dirección de su efecto.
- Las conclusiones dependen de la procedencia y calidad de los datos, que no están completamente documentadas en las fuentes consultadas.

## Estructura del proyecto

```text
├── data/bronce/loan_data_new.csv  # Dataset utilizado en el modelado
├── prepocess_data.qmd             # Exploración de datos
├── modelado.qmd                  # Modelado, evaluación e interpretabilidad
└── README.md
```
