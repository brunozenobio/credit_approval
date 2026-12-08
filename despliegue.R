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
  titlePanel('Presentacion modelo de Arbol para la aprobacion de prestamos'),
  tabsetPanel(
    ##Panel 1
    tabPanel('Resultado en volumenes de datos',
    value_box(title = 'Registros',value=nrow(datos)),
    plotOutput('distribucion_y'),
    sliderInput('treshold','Treshold',1,100,50,5),
    tableOutput('confussion_m')
    ),
    
      
  ##Panel2
    tabPanel('Predicciones puntuales')
  )



)

server <- function(input,output,session){
  output$distribucion_y <- renderPlot({
    ggplot(datos,aes(x=`Loan Status`,fill=`Loan Status`))+geom_bar()
  })
  tresh <- reactive({
    req(input$treshold)
    input$treshold})
  proba <- model$model$predict_proba((datos |> select(-`Loan Status`)))[,2]
  pred <- reactive({
  as.integer(proba > tresh() / 100)
  })
 
  output$confussion_m <- renderTable({
  confussion <- table(Real = factor(datos$`Loan Status`,levels=c(0,1)),Predicho=factor(pred(),levels=c(0,1)))
  as.data.frame.matrix(confussion)

  },rownames=TRUE)
}

shinyApp(ui,server)
