### IMPORTAMOS EL MODELO Y LOS DATOS DE TESTEO
library(reticulate)
use_virtualenv('/home/bruno/Projects/r_proyects/credit_approval/.venv',required=TRUE)
py_config()

joblib <- import('joblib')

model <- joblib$load('modelo.joblib')

datos <- read.csv('data/gold/test_data.csv',check.names=FALSE)

#proba <- model$model$predict_proba(datos)[,2]
#pred <- as.integer(proba > model$trehshold)

#### APLICACION
library(shiny) 
library(bslib)
library(tidyverse) 
library(ggplot2) 
library(plotly) # para hacer los graficos interactivos 
library(DT) # para tablas interactivas

# Reutilizar los mismos sorteos hace reproducible la comparación entre umbrales.
n_remuestras <- 2000L
sorteos_bootstrap <- withr::with_seed(1, runif(n_remuestras))

dashboard_theme <- bs_theme(
  version = 5,
  bg = "#eef3f8",
  fg = "#152b3c",
  primary = "#075e59",
  base_font = font_collection("system-ui", "sans-serif"),
  "border-radius" = "0.75rem"
)

ui <- fluidPage(
  theme = dashboard_theme,
  title = "Credit Approval",
  lang = "es",
  tags$head(tags$style(HTML("
    .loan-dashboard { max-width: 1180px; margin: 0 auto; padding: 1.25rem 0 2rem; }
    .loan-header {
      margin-bottom: 1.25rem;
      padding: clamp(1.25rem, 4vw, 2.5rem);
      border-radius: 1rem;
      background: linear-gradient(120deg, #152b3c, #075e59);
      color: #fff;
    }
    .loan-header h1 { font-size: clamp(1.7rem, 5vw, 2.65rem); font-weight: 750; }
    .loan-header p { margin: 0; color: #d8eeee; }
    .loan-dashboard .nav-tabs .nav-link { font-weight: 600; }
    .loan-dashboard .nav-tabs .nav-link.active { background: #fff; }
    .loan-dashboard .tab-content { padding-top: 1rem; }
    .loan-summary { margin-bottom: 1.25rem; }
    .loan-summary .bslib-value-box { height: 100%; }
    .loan-panel { border-color: #cdd9e2; box-shadow: 0 4px 14px rgb(21 43 60 / 8%); }
    .loan-panel .card-header { background: #f8fafc; }
    .loan-panel h2 { margin: 0; font-size: 1.05rem; font-weight: 700; }
    .loan-matrix { width: 100%; border-collapse: separate; border-spacing: .35rem; }
    .loan-matrix caption {
      caption-side: top;
      padding: 0 .35rem .25rem;
      color: #42576a;
      font-size: .85rem;
    }
    .loan-matrix th { color: #42576a; font-size: .8rem; font-weight: 650; }
    .loan-matrix thead th { text-align: center; }
    .loan-matrix tbody th { vertical-align: middle; }
    .loan-matrix tbody td {
      width: 38%;
      padding: .65rem .25rem;
      border: 1px solid;
      border-radius: .65rem;
      text-align: center;
      vertical-align: middle;
    }
    .loan-matrix td.loan-matrix-correct {
      background: #e0f3ee;
      border-color: #b8e1d8;
      color: #075e59;
    }
    .loan-matrix td.loan-matrix-error {
      background: #fff0e4;
      border-color: #f0d3b9;
      color: #883f20;
    }
    .loan-matrix-count {
      display: block;
      font-size: clamp(1.25rem, 3vw, 1.85rem);
      font-variant-numeric: tabular-nums;
      font-weight: 750;
      line-height: 1.15;
    }
    .loan-matrix-label { display: block; margin-top: .2rem; font-size: .75rem; }
    .loan-dashboard .irs--shiny .irs-bar,
    .loan-dashboard .irs--shiny .irs-single { background: #075e59; border-color: #075e59; }
    .loan-dashboard .irs--shiny .irs-single::before { border-top-color: #075e59; }
  "))),
  div(
    class = "loan-dashboard",
    tags$header(
      class = "loan-header",
      tags$h1("Aprobación de préstamos"),
      tags$p("Evaluación del árbol de decisión sobre datos de prueba")
    ),
    tabsetPanel(
      tabPanel(
        "Evaluación",
        layout_columns(
          class = "loan-summary",
          col_widths = breakpoints(xs = c(12, 12, 12), md = c(4, 4, 4)),
          gap = "1.25rem",
          fill = FALSE,
          value_box(
            title = "Registros de prueba",
            value = format(nrow(datos), big.mark = ".", decimal.mark = ",", scientific = FALSE),
            theme = "primary"
          ),
          uiOutput("recall"),
          uiOutput("spec")
        ),
        layout_columns(
          col_widths = breakpoints(xs = c(12, 12), lg = c(7, 5)),
          gap = "1.25rem",
          fill = FALSE,
          card(
            class = "loan-panel",
            card_header(tags$h2("Distribución de clases")),
            card_body(plotOutput("distribucion_y", height = "260px"))
          ),
          card(
            class = "loan-panel",
            card_header(tags$h2("Matriz de confusión")),
            card_body(
              sliderInput("treshold", "Umbral de aprobación", 1, 100, model$threshold * 100, 5,
                          post = "%", width = "100%"),
              uiOutput("confussion_m")
            )
          )
        ),
        card(
          class = "loan-panel",
          card_header(tags$h2("Bootstrap de la especificidad")),
          card_body(
            tags$p(
              "Se remuestrean con reemplazo los rechazos observados en prueba,",
              "manteniendo fijo el modelo. Las líneas punteadas marcan",
              "los percentiles 2,5 y 97,5 para el umbral actual."
            ),
            plotOutput("bootstrap_especificidad", height = "260px")
          )
        )
      ),
      tabPanel(
        "Predicciones puntuales",
        layout_columns(
          col_widths = breakpoints(xs = c(12, 12), lg = c(8, 4)),
          gap = "1.25rem",
          fill = FALSE,
          card(
            class = "loan-panel",
            card_header(tags$h2("Simular una solicitud")),
            card_body(
              tags$p("Modificá los valores de ejemplo y pulsá «Predecir». Ingresá el monto y los ingresos en la misma moneda."),
              tags$h3(class = "h6", "Datos de la persona"),
              layout_columns(
                col_widths = breakpoints(xs = c(12, 12, 12), md = c(4, 4, 4)),
                numericInput("sol_edad", "Edad (años)", 35, min = 1),
                selectInput("sol_genero", "Género (según el dataset)",
                            c("Femenino" = "female", "Masculino" = "male")),
                selectInput("sol_educacion", "Nivel educativo",
                            c("Secundaria" = "High School", "Grado asociado" = "Associate",
                              "Licenciatura" = "Bachelor", "Maestría" = "Master",
                              "Doctorado" = "Doctorate"), selected = "Bachelor"),
                numericInput("sol_ingreso", "Ingresos anuales", 70000, min = 0, step = 0.01),
                numericInput("sol_experiencia", "Experiencia laboral (años)", 10, min = 0),
                selectInput("sol_vivienda", "Situación de vivienda",
                            c("Alquiler" = "RENT", "Propia" = "OWN",
                              "Hipoteca" = "MORTGAGE", "Otra" = "OTHER"))
              ),
              tags$h3(class = "h6", "Préstamo e historial crediticio"),
              layout_columns(
                col_widths = breakpoints(xs = c(12, 12, 12), md = c(4, 4, 4)),
                numericInput("sol_monto", "Monto solicitado", 10000, min = 0, step = 0.01),
                selectInput("sol_finalidad", "Finalidad",
                            c("Personal" = "PERSONAL", "Educación" = "EDUCATION",
                              "Salud" = "MEDICAL", "Mejora de vivienda" = "HOMEIMPROVEMENT",
                              "Negocio" = "VENTURE", "Consolidación de deuda" = "DEBTCONSOLIDATION")),
                numericInput("sol_tasa", "Tasa de interés (%)", 12, min = 0, step = 0.01),
                numericInput("sol_historial", "Antigüedad del historial (años)", 8, min = 0),
                numericInput("sol_puntaje", "Puntaje crediticio", 650, min = 0),
                selectInput("sol_antecedente", "Antecedente registrado (Previous Loan)",
                            c("No" = "No", "Sí" = "Yes"))
              ),
              actionButton("predecir", "Predecir", class = "btn-primary")
            )
          ),
          card(
            class = "loan-panel",
            card_header(tags$h2("Resultado de la simulación")),
            card_body(
              uiOutput("prediccion_individual", role = "status"),
              tags$p(class = "text-body-secondary mb-0",
                     "Demostración educativa de decisiones históricas. El resultado no es una decisión crediticia ni mide el riesgo de impago.")
            )
          )
        )
      )
    )
  )
)

server <- function(input,output,session){
  output$distribucion_y <- renderPlot({
    ggplot(datos, aes(x = factor(`Loan Status`), fill = factor(`Loan Status`))) +
      geom_bar(width = 0.58) +
      scale_x_discrete(labels = c("0" = "Rechazo", "1" = "Aprobación")) +
      scale_fill_manual(values = c("0" = "#334f68", "1" = "#087e74"), guide = "none") +
      scale_y_continuous(labels = scales::label_number(big.mark = ".", decimal.mark = ",")) +
      labs(x = NULL, y = "Registros") +
      theme_minimal(base_size = 13) +
      theme(
        axis.text = element_text(colour = "#42576a"),
        panel.grid.major.x = element_blank(),
        panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(colour = "#e3eaf0")
      )
  }, alt = "Frecuencias observadas de rechazo y aprobación.")
  tresh <- reactive({
    req(input$treshold)
    input$treshold})
  proba <- model$model$predict_proba((datos |> select(-`Loan Status`)))[,2]
  pred <- reactive({
  as.integer(proba > tresh() / 100)
  })
  matriz_confusion <- reactive({
    table(
      Real = factor(datos$`Loan Status`, levels = c(0, 1)),
      Predicho = factor(pred(), levels = c(0, 1))
    )
  })

  bootstrap_especificidad <- reactive({
    matriz <- matriz_confusion()
    n_rechazos <- sum(matriz["0", ])
    if (n_rechazos == 0) {
      return(NULL)
    }

    especificidad <- matriz["0", "0"] / n_rechazos
    # Al remuestrear aciertos (1) y errores (0), su suma sigue una binomial.
    replicas <- qbinom(sorteos_bootstrap, size = n_rechazos, prob = especificidad) / n_rechazos
    list(
      estimacion = especificidad,
      replicas = replicas,
      intervalo = quantile(replicas, c(0.025, 0.975), names = FALSE),
      n_rechazos = n_rechazos
    )
  })

  formato_porcentaje <- scales::label_percent(accuracy = 0.01, decimal.mark = ",")

  solicitud <- reactive({
    list(
      Age = input$sol_edad,
      Gender = input$sol_genero,
      Education = input$sol_educacion,
      `Person Income` = input$sol_ingreso,
      `Employee Experience` = input$sol_experiencia,
      `Home Onwership` = input$sol_vivienda,
      `Loan Amount` = input$sol_monto,
      `Loan Intent` = input$sol_finalidad,
      `Loan interest Rate` = input$sol_tasa,
      `Credit History` = input$sol_historial,
      `Credit Score` = input$sol_puntaje,
      `Previous Loan` = input$sol_antecedente
    )
  })

  solicitud_enviada <- eventReactive(input$predecir, solicitud())

  probabilidad_individual <- reactive({
    campos <- solicitud_enviada()
    positivos <- campos[c("Age", "Person Income", "Loan Amount")]
    no_negativos <- campos[c("Employee Experience", "Loan interest Rate", "Credit History", "Credit Score")]
    es_numero <- function(valor) is.numeric(valor) && length(valor) == 1L && is.finite(valor)
    validate(
      need(all(vapply(campos, function(valor) length(valor) == 1L, logical(1))),
           "Completá todos los campos."),
      need(all(vapply(positivos, function(valor) es_numero(valor) && valor > 0, logical(1))),
           "La edad, los ingresos y el monto deben ser números mayores que cero."),
      need(all(vapply(no_negativos, function(valor) es_numero(valor) && valor >= 0, logical(1))),
           "La experiencia, la tasa, la antigüedad y el puntaje deben ser números no negativos.")
    )

    caso <- as.data.frame(campos, check.names = FALSE)
    caso$`Loan percentage` <- round(caso$`Loan Amount` / caso$`Person Income`, 2)
    caso$log_amt <- log1p(caso$`Person Income`)
    probabilidad <- tryCatch(model$model$predict_proba(caso)[1, 2], error = function(e) NA_real_)
    validate(need(is.finite(probabilidad), "No se pudo calcular el resultado. Revisá los valores ingresados."))
    probabilidad
  })

  output$prediccion_individual <- renderUI({
    if (is.null(input$predecir) || input$predecir == 0) {
      return(tags$p("Pulsá «Predecir» para simular la solicitud."))
    }

    if (!identical(solicitud_enviada(), solicitud())) {
      return(tags$p("Cambiaste los datos. Pulsá «Predecir» para actualizar el resultado."))
    }

    probabilidad <- probabilidad_individual()
    umbral <- model$threshold
    aprobada <- probabilidad > umbral
    tagList(
      value_box(
        title = "Clase predicha",
        value = if (aprobada) "Aprobación" else "Rechazo",
        theme = if (aprobada) "success" else "secondary",
        tags$div("Probabilidad de aprobación estimada por el árbol: ",
                 formato_porcentaje(probabilidad))
      ),
      tags$p(class = "mt-3", "Umbral fijo de validación: ", formato_porcentaje(umbral), ".")
    )
  })

  output$recall <- renderUI({
    matriz <- matriz_confusion()
    recall <- matriz["1", "1"] / sum(matriz["1", ])
    tema <- if (is.nan(recall)) {
      "secondary"
    } else if (recall >= 0.80) {
      "success"
    } else {
      "danger"
    }
    value_box(
      title = "Recall · Aprobaciones correctas",
      value = if (is.nan(recall)) "Sin datos" else formato_porcentaje(recall),
      theme = tema
    )
  })

  output$spec <- renderUI({
    bootstrap <- bootstrap_especificidad()
    value_box(
      title = "Especificidad · Rechazos correctos",
      value = if (is.null(bootstrap)) "Sin datos" else formato_porcentaje(bootstrap$estimacion),
      if (!is.null(bootstrap)) {
        tags$div("IC bootstrap del 95 %: ", paste(formato_porcentaje(bootstrap$intervalo), collapse = " – "))
      },
      theme = "primary"
    )
  })

  output$bootstrap_especificidad <- renderPlot({
    bootstrap <- bootstrap_especificidad()
    validate(need(!is.null(bootstrap), "No hay rechazos observados en el conjunto de prueba."))
    ancho <- max(1 / bootstrap$n_rechazos, diff(range(bootstrap$replicas)) / 25)

    ggplot(data.frame(especificidad = bootstrap$replicas), aes(x = especificidad)) +
      geom_histogram(binwidth = ancho, fill = "#087e74") +
      geom_vline(xintercept = bootstrap$intervalo, linetype = "dashed", colour = "#334f68") +
      scale_x_continuous(labels = formato_porcentaje) +
      labs(x = "Especificidad", y = "Remuestras",
           subtitle = paste(format(n_remuestras, big.mark = ".", decimal.mark = ","), "remuestras")) +
      theme_minimal(base_size = 13)
  }, alt = "Distribución bootstrap de la especificidad. Las líneas punteadas delimitan el intervalo del 95 %.")

  output$confussion_m <- renderUI({
    matriz <- matriz_confusion()
    celda <- function(conteo, etiqueta, estilo) {
      tags$td(
        class = estilo,
        tags$strong(class = "loan-matrix-count",
                    format(conteo, big.mark = ".", decimal.mark = ",", scientific = FALSE)),
        tags$span(class = "loan-matrix-label", etiqueta)
      )
    }

    tags$table(
      class = "loan-matrix",
      tags$caption("Filas: clase real · Columnas: clase predicha"),
      tags$thead(
        tags$tr(
          tags$td(),
          tags$th(scope = "col", "Rechazo"),
          tags$th(scope = "col", "Aprobación")
        )
      ),
      tags$tbody(
        tags$tr(
          tags$th(scope = "row", "Rechazo"),
          celda(matriz["0", "0"], "Acierto", "loan-matrix-correct"),
          celda(matriz["0", "1"], "Falsa aprobación", "loan-matrix-error")
        ),
        tags$tr(
          tags$th(scope = "row", "Aprobación"),
          celda(matriz["1", "0"], "Falso rechazo", "loan-matrix-error"),
          celda(matriz["1", "1"], "Acierto", "loan-matrix-correct")
        )
      )
    )
  })
}

shinyApp(ui,server)
