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
        )
      ),
      tabPanel("Predicciones puntuales")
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

  formato_porcentaje <- scales::label_percent(accuracy = 0.01, decimal.mark = ",")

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
    matriz <- matriz_confusion()
    especificidad <- matriz["0", "0"] / sum(matriz["0", ])
    
    value_box(
      title = "Especificidad · Rechazos correctos",
      value = if (is.nan(especificidad)) "Sin datos" else formato_porcentaje(especificidad),
      theme = 'primary'
    )
  })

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
