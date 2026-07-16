# ============================================================
# 03_app.R — Shiny App: Deteccion de Fraude (Lead.AI v2)
# v2: Set de variables optimizado (14 vars + feature engineering)
# ============================================================

library(shiny)
library(caret)
library(shinythemes)

# ── CARGAR MODELO Y PREPROCESADOR ──
setwd("C:/Users/HP VICTUS/Documents/R-Predic")
load("modelo/modelo_fraude.RData")
load("data/preprocesador.RData")

# ── UI ──
# Categorias de alto riesgo (segun dataset)
high_risk_cats <- c("gambling", "luxury_goods", "online_services", "travel")

ui <- fluidPage(
  titlePanel("Deteccion de Fraude — Lead.AI v2"),
  theme = shinythemes::shinytheme("flatly"),

  sidebarLayout(
    sidebarPanel(
      width = 4,
      h4(icon("credit-card"), " Datos de la Transaccion"),

      selectInput("transaction_hour", "Hora del dia",
                  choices = setNames(0:23, paste0(0:23, ":00")),
                  selected = 14),

      numericInput("transaction_amount", "Monto de la transaccion (USD)",
                   value = 500, min = 0, max = 15000),

      selectInput("merchant_category", "Categoria de comerciante",
                  choices = c("gambling", "online_services", "fuel",
                              "travel", "luxury_goods", "fashion",
                              "digital_subscriptions", "grocery",
                              "electronics", "restaurant")),

      selectInput("transaction_type", "Tipo de transaccion",
                  choices = c("online", "pos",
                              "card_present_moto", "atm_withdrawal")),

      selectInput("device_type", "Tipo de dispositivo",
                  choices = c("mobile", "desktop", "tablet", "wearable")),

      selectInput("transaction_country", "Pais",
                  choices = c("US", "CA", "UK", "AU", "BR",
                              "FR", "DE", "IN", "NG", "MX")),

      selectInput("geo_location_region", "Region geografica",
                  choices = c("North America", "Europe", "Africa",
                              "Asia", "South America")),

      checkboxInput("is_international", "Es internacional", value = FALSE),

      # is_high_risk_merchant_category se calcula automaticamente
      # (no es un checkbox manual para evitar incoherencia)
      tags$p(tags$em("*Alto riesgo se calcula segun la categoria seleccionada"),
             style = "color: #888; font-size: 12px;"),

      hr(),

      checkboxInput("tiene_historial",
                    "Cliente tiene historial?", value = FALSE),

      conditionalPanel(
        "input.tiene_historial == true",
        h4(icon("history"), " Historial del Cliente"),
        numericInput("previous_chargebacks", "Chargebacks previos",
                     value = 0, min = 0, max = 5),
        numericInput("customer_risk_score",
                     "Score riesgo cliente (0-8)",
                     value = 0.5, min = 0, max = 8, step = 0.1),
        numericInput("transaction_velocity_1h",
                     "Velocidad transacciones (1h)",
                     value = 0, min = 0, max = 8),
        numericInput("transaction_velocity_24h",
                     "Velocidad transacciones (24h)",
                     value = 2, min = 0, max = 15)
      ),

      hr(),
      actionButton("predecir", "Predecir Fraude",
                   class = "btn-primary btn-lg btn-block")
    ),

    mainPanel(
      width = 8,
      h4(icon("chart-bar"), " Resultado de la Prediccion"),
      plotOutput("semaforo", height = "160px"),
      br(),
      verbatimTextOutput("resultado_texto"),
      br(),
      h4(icon("list"), " Historial de Predicciones (esta sesion)"),
      tableOutput("historial")
    )
  )
)

# ── SERVER ──
server <- function(input, output, session) {

  historial <- reactiveVal(data.frame(
    Hora = character(),
    Monto = numeric(),
    Score = numeric(),
    Riesgo = character(),
    Historial = character(),
    stringsAsFactors = FALSE
  ))

  observeEvent(input$predecir, {

    # ── 1. Construir dataframe ──
    hr <- as.numeric(input$transaction_hour)
    input_df <- data.frame(
      transaction_hour = hr,
      previous_chargebacks = ifelse(input$tiene_historial,
                                     input$previous_chargebacks, 0),
      is_international = as.numeric(input$is_international),
      is_high_risk_merchant_category =
        as.numeric(input$merchant_category %in% high_risk_cats),
      customer_risk_score = ifelse(input$tiene_historial,
          input$customer_risk_score, 0),
      transaction_amount = input$transaction_amount,
      transaction_velocity_1h = ifelse(input$tiene_historial,
          input$transaction_velocity_1h, 0),
      transaction_velocity_24h = ifelse(input$tiene_historial,
          input$transaction_velocity_24h, 0),
      merchant_category = input$merchant_category,
      transaction_country = input$transaction_country,
      device_type = input$device_type,
      transaction_type = input$transaction_type,
      geo_location_region = input$geo_location_region,
      stringsAsFactors = FALSE
    )

    # ── 2. Feature engineering ──
    input_df$risk_chargeback_int <- input_df$customer_risk_score *
      input_df$previous_chargebacks
    input_df$is_high_risk_hour <- as.integer(
      hr %in% c(0, 1, 2, 3, 4, 23))

    # ── 2b. Limitar monto al rango del training (evita overflow en sigmoid) ──
    input_df$transaction_amount <- min(input_df$transaction_amount, 15000)

    # ── 2c. Log-transform consistente con el preprocesamiento de entrenamiento ──
    if (exists("log_aplicado") && isTRUE(log_aplicado)) {
      input_df$transaction_amount <- log1p(input_df$transaction_amount)
    }

    # ── 3. Convertir categoricas a factor ──
    for (col in categoricas) {
      input_df[[col]] <- factor(input_df[[col]],
                                 levels = niveles_categoricas[[col]])
    }

    # ── 4. Aplicar one-hot encoding ──
    ohe <- predict(dummies, input_df)

    # ── 5. Combinar numericas + binarias + one-hot ──
    binarias <- c("is_international", "is_high_risk_merchant_category",
                  "is_high_risk_hour")
    df_final <- cbind(input_df[, numericas], input_df[, binarias, drop = FALSE], ohe)

    # ── 6. Escalar numericas (solo numericas, no binarias) ──
    df_final[, numericas] <- predict(scaler, df_final[, numericas, drop = FALSE])

    # ── 7. Reordenar columnas ──
    for (col in colnames_train) {
      if (!(col %in% colnames(df_final))) {
        df_final[[col]] <- 0
      }
    }
    df_final <- df_final[, colnames_train]

    # ── 8. Predecir ──
    score <- as.numeric(predict(modelo, as.matrix(df_final)))

    # ── 9. Determinar nivel de riesgo ──
    if (score > 0.7) {
      color <- "#E63946"
      texto <- "ALTO RIESGO DE FRAUDE"
      riesgo <- "ALTO"
    } else if (score > 0.3) {
      color <- "#F4A261"
      texto <- "RIESGO MODERADO - Revisar"
      riesgo <- "MODERADO"
    } else {
      color <- "#2A9D8F"
      texto <- "TRANSACCION NORMAL"
      riesgo <- "BAJO"
    }

    # ── 10. Semaforo visual ──
    output$semaforo <- renderPlot({
      par(mar = c(0, 0, 0, 0))
      plot(1, type = "n", xlim = c(0, 1), ylim = c(0, 1),
           axes = FALSE, xlab = "", ylab = "")
      rect(0, 0, 1, 1, col = color, border = NA)
      text(0.5, 0.5,
           paste0(texto, "\n\nProbabilidad: ", round(score * 100, 1), "%"),
           cex = 1.6, font = 2, col = "white")
    })

    # ── 11. Texto detallado ──
    output$resultado_texto <- renderText({
      paste0(
        "========================================\n",
        " Score de fraude: ", round(score * 100, 2), "%\n",
        " Nivel de riesgo: ", riesgo, "\n",
        " Tiene historial: ", ifelse(input$tiene_historial, "SI", "NO"), "\n",
        " Chargebacks previos: ",
        ifelse(input$tiene_historial, input$previous_chargebacks, "N/A"),
        " | Risk Score: ",
        ifelse(input$tiene_historial, input$customer_risk_score, "N/A"),
        "\n",
        " Monto: ", input$transaction_amount, "\n",
        " Hora: ", hr, ":00\n",
        "========================================"
      )
    })

    # ── 12. Actualizar historial ──
    nueva_fila <- data.frame(
      Hora = paste0(hr, ":00"),
      Monto = input$transaction_amount,
      Score = round(score * 100, 1),
      Riesgo = riesgo,
      Historial = ifelse(input$tiene_historial, "SI", "NO"),
      stringsAsFactors = FALSE
    )
    historial(rbind(historial(), nueva_fila))
    output$historial <- renderTable(historial())
  })
}

shinyApp(ui = ui, server = server)
