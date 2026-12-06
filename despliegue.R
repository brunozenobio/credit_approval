### IMPORTAMOS EL MODELO Y LOS DATOS DE TESTEO
library(reticulate)
use_virtualenv('/Users/brunozenobio/projects/credit_appoval/.venv',required=TRUE)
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

ui <- fluidPage(
  titlePanel('Presentacion modelo de Arbol para la aprobacion de prestamos'),
  tabsetPanel(
    ##Panel 1
    tabPanel('Resultado en volumenes de datos',
    value_box(title = 'Registros',value=nrow(datos)),
      plotOutput('distribucion_y')
    ),
      
  ##Panel2
    tabPanel('Predicciones puntuales')
  )



)

server <- function(input,output,session){
  output$distribucion_y <- renderPlot({
    ggplot(datos,aes(x=`Loan Status`,fill=`Loan Status`))+geom_bar()
  })
}

shinyApp(ui,server)
