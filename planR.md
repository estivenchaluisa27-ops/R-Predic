# PLAN DE IMPLEMENTACION — Red Neuronal + Shiny App para Deteccion de Fraude

## Dataset: leadai_fraud_v2.csv (Lead.AI v2)
## Stack: R + RSNNS + Shiny
## Fecha: 2026-07-15

---

## 1. CONTEXTO

### 1.1 Dataset elegido
- **Archivo:** `leadai_fraud_v2.csv`
- **Filas:** 100,000 | **Columnas:** 21 (20 features + 1 target)
- **Tasa de fraude:** 1.5% (1,500 fraudes / 98,500 normales)
- **Origen:** Dataset sintetico Lead.AI v2

### 1.2 Balance de clases
- **Normal:** 98,500 (98.5%)
- **Fraud:** 1,500 (1.5%)
- Razon de desbalance: ~66:1

### 1.3 ¿Es 1.5% realista?
Segun benchmarks de la industria 2023-2024:

| Contexto                     | Tasa tipica | Fuente                              |
|------------------------------|-------------|-------------------------------------|
| Banca global (promedio)      | 0.1% - 0.5% | Nilson Report 2023                 |
| E-commerce (Europa/EE.UU.)   | 1% - 3%     | Juniper Research 2023              |
| Pagos online (Latam)         | 1.5% - 4%   | Americas Market Intelligence 2023  |
| Fintech (neobancos)          | 0.8% - 2.5% | McKinsey 2024                      |
| **Lead.AI v2 (sintetico)**   | **1.5%**    | **Dentro del rango realista**       |

**Conclusion:** 1.5% es realista para e-commerce/fintech en mercados emergentes.
Con 1,500 fraudes hay suficiente señal para entrenar. El problema real empieza
con tasas < 0.1% (~100 fraudes). El desbalance se maneja con sobremuestreo.

### 1.4 Estado actual del proyecto
```
R-Predic/
├── leadai_fraud_v2.csv          ← dataset (100K filas, 21 cols, 1.5% fraude)
├── planR.md                     ← ESTE ARCHIVO
└── (scripts por crear)
```

### 1.5 Entorno R detectado
- **R version:** 4.5.3 (2026-03-11 ucrt)
- **OS:** Windows 11 x64
- **Paquetes instalados:** RSNNS 0.4-18, shiny 1.13.0, shinydashboard 0.7.3
- **Paquetes a verificar/instalar:** caret, pROC, PRROC, tidyverse

---

## 2. LAS 21 COLUMNAS Y SU TRATAMIENTO

### 2.1 Inventario completo

| # | Columna                              | Tipo        | Tratamiento         | Requiere historial? |
|---|--------------------------------------|-------------|---------------------|---------------------|
| 1 | transaction_id                       | ID          | **DROP**            | —                   |
| 2 | customer_id                          | ID          | **DROP**            | —                   |
| 3 | transaction_hour                     | Numerica    | Escalado            | No                  |
| 4 | transaction_day_of_week              | Numerica    | One-hot (7 niveles) | No                  |
| 5 | account_age_days                     | Numerica    | Escalado            | **SI**              |
| 6 | previous_chargebacks                 | Numerica    | Escalado            | **SI**              |
| 7 | merchant_category                     | Categorica  | One-hot             | No                  |
| 8 | transaction_country                   | Categorica  | One-hot             | No                  |
| 9 | device_type                          | Categorica  | One-hot             | No                  |
| 10| transaction_type                     | Categorica  | One-hot             | No                  |
| 11| geo_location_region                  | Categorica  | One-hot             | No                  |
| 12| is_international                      | Binaria     | Ya 0/1              | No                  |
| 13| is_high_risk_merchant_category       | Binaria     | Ya 0/1              | No                  |
| 14| is_weekend                            | Binaria     | Ya 0/1              | No                  |
| 15| customer_total_transactions_30d      | Numerica    | Escalado            | **SI**              |
| 16| customer_risk_score                  | Numerica    | Escalado            | **SI**              |
| 17| transaction_amount                   | Numerica    | Escalado            | No                  |
| 18| avg_transaction_amount_30d_customer  | Numerica    | Escalado            | **SI**              |
| 19| transaction_velocity_1h              | Numerica    | Escalado            | **SI**              |
| 20| transaction_velocity_24h             | Numerica    | Escalado            | **SI**              |
| 21| **risk_label**                       | **TARGET**  | Ya 0/1              | —                   |

### 2.2 Features para cliente nuevo (cold-start) — features inmediatas

Las siguientes **13 features** NO requieren historial del cliente:
1. transaction_hour (ya numero 0-23)
2. transaction_day_of_week (one-hot 7 niveles)
3. merchant_category (one-hot)
4. transaction_country (one-hot)
5. device_type (one-hot)
6. transaction_type (one-hot)
7. geo_location_region (one-hot)
8. is_international (ya 0/1)
9. is_high_risk_merchant_category (ya 0/1)
10. is_weekend (ya 0/1)
11. transaction_amount
12. (las one-hot expandidas que aplican)

### 2.3 Features que requieren historial — se imputan a 0 en cold-start

1. account_age_days → imputar 0
2. previous_chargebacks → imputar 0
3. customer_total_transactions_30d → imputar 0
4. customer_risk_score → imputar 0.5 (neutro, escala 0-1)
5. avg_transaction_amount_30d_customer → imputar 0
6. transaction_velocity_1h → imputar 0
7. transaction_velocity_24h → imputar 0

---

## 3. ARQUITECTURA DEL PROYECTO

### 3.1 Estructura de archivos

```
R-Predic/
├── leadai_fraud_v2.csv            (dataset - ya existe)
├── planR.md                        (este archivo)
│
├── 01_preprocesamiento.R          (NUEVO - encoding + FE + split + balanceo)
├── 02_red_neuronal.R              (NUEVO - MLP + baseline logit + cold-start)
├── 03_app.R                       (NUEVO - Shiny app con UI sencilla)
│
├── data/
│   ├── X_train.csv                (output de 01)
│   ├── y_train.csv                (output de 01)
│   ├── X_val.csv                  (output de 01)
│   ├── y_val.csv                  (output de 01)
│   ├── X_test.csv                 (output de 01)
│   ├── y_test.csv                 (output de 01)
│   └── preprocesador.RData         (scaler + niveles de factores, para Shiny)
│
└── modelo/
    └── modelo_fraude.RData        (output de 02)
```

### 3.2 Pipeline visual

```
leadai_fraud_v2.csv (100K x 21)
        │
        ▼
  01_preprocesamiento.R
  ├── Drop: transaction_id, customer_id (IDs)
  ├── One-hot encoding: 6 categoricas
  ├── Label encoding: 3 binarias (ya 0/1, no requieren transform)
  ├── StandardScaler en numericas
  ├── Split 70/15/15 estratificado
  ├── Sobremuestreo de clase minoritaria en train
  └── Export: 6 CSVs + preprocesador.RData
        │
        ▼
  02_red_neuronal.R
  ├── Cargar 6 CSVs
  ├── Feature dropout por data augmentation (30% train con features historicas=0)
  ├── Baseline: Regresion logistica (glm binomial)
  ├── Modelo: RSNNS::mlp(size = c(64, 32, 16), maxit = 150)
  ├── Evaluacion: AUC-ROC, Recall, Precision, F1, matriz de confusion
  ├── Comparativa 1: Logit vs MLP
  ├── Comparativa 2: MLP con vs sin features historicas (cold-start)
  └── save(modelo, "modelo/modelo_fraude.RData")
        │
        ▼
  03_app.R (Shiny)
  ├── UI SENCILLA: formulario con sliders y dropdowns
  ├── Checkbox "¿Cliente tiene historial?" → habilita 7 features historicas
  ├── Cargar preprocesador.RData + modelo_fraude.RData
  ├── Aplicar mismo encoding + escalado al input
  ├── predict(modelo, input) → probabilidad
  ├── Output: semaforo ROJO/AMARILLO/VERDE + score numerico
  └── Tabla de ultimas predicciones (historial de la sesion)
```

---

## 4. SCRIPT 01: Preprocesamiento (`01_preprocesamiento.R`)

### 4.1 Objetivo
Tomar `leadai_fraud_v2.csv` (100K x 21) y producir 6 CSVs listos para
entrenamiento + un archivo `.RData` con el preprocesador para uso en Shiny.

### 4.2 Estructura del script (pseudocodigo)

```r
# ── 1. SETUP ──
library(tidyverse); library(caret)
setwd("C:/Users/HP VICTUS/Documents/R-Predic")
set.seed(42)

# ── 2. CARGAR DATOS ──
df <- read.csv("leadai_fraud_v2.csv")
cat("Dimensiones:", dim(df), "\n")
cat("Valores nulos:", sum(is.na(df)), "\n")

# ── 3. ELIMINAR IDs ──
df <- df %>% select(-transaction_id, -customer_id)

# ── 4. ONE-HOT ENCODING CATEGORICAS ──
# merchant_category, transaction_country, device_type,
# transaction_type, geo_location_region, transaction_day_of_week
categoricas <- c("merchant_category", "transaction_country", "device_type",
                 "transaction_type", "geo_location_region",
                 "transaction_day_of_week")
dummies <- dummyVars(~ ., data = df[, categoricas], fullRank = TRUE)
ohe <- predict(dummies, df)
df <- cbind(df %>% select(-all_of(categoricas)), ohe)

# ── 5. ESCALADO NUMERICAS ──
numericas <- c("transaction_hour", "account_age_days",
                "previous_chargebacks", "customer_total_transactions_30d",
                "customer_risk_score", "transaction_amount",
                "avg_transaction_amount_30d_customer",
                "transaction_velocity_1h", "transaction_velocity_24h")
scaler <- preProcess(df[, numericas], method = c("center", "scale"))
df[, numericas] <- predict(scaler, df)

# Guardar scaler + dummies + listas para Shiny
save(scaler, dummies, numericas, categoricas,
     colnames_train = colnames(df),
     file = "data/preprocesador.RData")

# ── 6. SPLIT 70/15/15 ESTRATIFICADO ──
train_index <- createDataPartition(df$risk_label, p = 0.70, list = FALSE)
train <- df[train_index, ]
temp   <- df[-train_index, ]
val_index <- createDataPartition(temp$risk_label, p = 0.50, list = FALSE)
val  <- temp[val_index, ]
test <- temp[-val_index, ]

cat("Train:", nrow(train), "| Fraudes:", sum(train$risk_label==1), "\n")
cat("Val:", nrow(val), "| Fraudes:", sum(val$risk_label==1), "\n")
cat("Test:", nrow(test), "| Fraudes:", sum(test$risk_label==1), "\n")

# ── 7. BALANCEO POR SOBREMUESTREO EN TRAIN ──
fraudes <- which(train$risk_label == 1)
normales <- which(train$risk_label == 0)
n_fraudes <- length(fraudes)
n_normales <- length(normales)
repeticiones <- floor(n_normales / n_fraudes) - 1
X_extra <- do.call(rbind, lapply(1:repeticiones,
                                  function(i) train[fraudes, ]))
train_bal <- rbind(train, X_extra)

cat("Train balanceado:", nrow(train_bal),
    "| Fraudes:", sum(train_bal$risk_label==1),
    sprintf("(%.1f%%)", mean(train_bal$risk_label==1)*100), "\n")

# ── 8. EXPORT ──
dir.create("data", showWarnings = FALSE)
X_train <- train_bal %>% select(-risk_label)
y_train <- train_bal$risk_label
X_val   <- val %>% select(-risk_label)
y_val   <- val$risk_label
X_test  <- test %>% select(-risk_label)
y_test  <- test$risk_label

write.csv(X_train, "data/X_train.csv", row.names = FALSE)
write.csv(y_train, "data/y_train.csv", row.names = FALSE)
write.csv(X_val,   "data/X_val.csv",   row.names = FALSE)
write.csv(y_val,   "data/y_val.csv",   row.names = FALSE)
write.csv(X_test,  "data/X_test.csv",  row.names = FALSE)
write.csv(y_test,  "data/y_test.csv",  row.names = FALSE)

# ── 9. GRAFICO ANTES vs DESPUES ──
par(mfrow = c(1,2), mar = c(5,5,4,2))
barplot(c(n_normales, n_fraudes), names.arg = c("Normal","Fraud"),
        col = c("#2D9596","#FF7B54"), main = "ANTES del balanceo",
        ylim = c(0, n_normales*1.15), las = 1)
barplot(c(sum(train_bal$risk_label==0), sum(train_bal$risk_label==1)),
        names.arg = c("Normal","Fraud"), col = c("#2D9596","#FF7B54"),
        main = "DESPUES del balanceo", ylim = c(0, n_normales*1.15), las = 1)
```

### 4.3 Output esperado
- `data/X_train.csv` — features de train (balanceado, ~66K extras)
- `data/y_train.csv` — target de train (balanceado)
- `data/X_val.csv` / `data/y_val.csv` — validation (sin balancear, 15K)
- `data/X_test.csv` / `data/y_test.csv` — test (sin balancear, 15K)
- `data/preprocesador.RData` — scaler + dummies + listas (para Shiny)

---

## 5. SCRIPT 02: Red Neuronal + Baseline Logit (`02_red_neuronal.R`)

### 5.1 Objetivo
1. Entrenar un **baseline de regresion logistica** (glm binomial)
2. Entrenar una **red neuronal MLP** con RSNNS aplicando feature dropout
3. Comparar Logit vs MLP
4. Evaluar cold-start (features historicas en 0)
5. Guardar el modelo

### 5.2 Estructura del script (pseudocodigo)

```r
# ── 1. SETUP ──
library(RSNNS); library(caret); library(pROC); library(PRROC)
setwd("C:/Users/HP VICTUS/Documents/R-Predic")
set.seed(123)

# ── 2. CARGAR DATOS ──
X_train <- read.csv("data/X_train.csv")
y_train <- read.csv("data/y_train.csv")
X_val   <- read.csv("data/X_val.csv")
y_val   <- read.csv("data/y_val.csv")
X_test  <- read.csv("data/X_test.csv")
y_test  <- read.csv("data/y_test.csv")

x_train <- as.matrix(X_train)
y_train <- as.numeric(y_train[,1])
x_val   <- as.matrix(X_val)
y_val   <- as.numeric(y_val[,1])
x_test  <- as.matrix(X_test)
y_test  <- as.numeric(y_test[,1])

cat("X_train:", dim(x_train), "\n")

# ── 3. FEATURE DROPOUT POR DATA AUGMENTATION ──
cols_historicas <- grep("account_age_days|previous_chargebacks|
                        customer_total_transactions_30d|customer_risk_score|
                        avg_transaction_amount_30d_customer|
                        transaction_velocity_1h|transaction_velocity_24h",
                        colnames(X_train))

n_aug <- floor(nrow(x_train) * 0.30)  # 30% extra
idx_aug <- sample(nrow(x_train), n_aug, replace = TRUE)
x_aug <- x_train[idx_aug, , drop = FALSE]
x_aug[, cols_historicas] <- 0
y_aug <- y_train[idx_aug]

x_train_aug <- rbind(x_train, x_aug)
y_train_aug <- c(y_train, y_aug)

cat("Train original:", nrow(x_train),
    "| + augmentation:", nrow(x_train_aug), "\n")

# ── 4. BASELINE: REGRESION LOGISTICA ──
cat("\n===== BASELINE: REGRESION LOGISTICA =====\n")
df_logit <- data.frame(x_train_aug, risk_label = y_train_aug)
model_logit <- glm(risk_label ~ ., data = df_logit,
                   family = binomial(), maxit = 50)

prob_logit <- as.numeric(predict(model_logit, data.frame(x_test),
                                  type = "response"))
pred_logit <- ifelse(prob_logit > 0.5, 1, 0)
roc_logit <- roc(y_test, prob_logit)
cat("AUC-ROC Logit:", round(auc(roc_logit), 4), "\n")

matriz_logit <- confusionMatrix(factor(pred_logit, levels=c(0,1)),
                                 factor(y_test, levels=c(0,1)),
                                 positive="1")
print(matriz_logit)

# ── 5. MODELO: RED NEURONAL MLP ──
cat("\n===== RED NEURONAL MLP =====\n")
inicio <- Sys.time()
modelo <- mlp(
  x = x_train_aug,
  y = y_train_aug,
  size = c(64, 32, 16),
  maxit = 150,
  learnFuncParams = c(0.01),
  hiddenActFunc = "Act_Logistic",
  outputActFunc = "Act_Logistic",
  inputsTest  = x_val,
  targetsTest = y_val
)
cat("Tiempo:", round(difftime(Sys.time(), inicio, units="mins"),2), "min\n")
plotIterativeError(modelo)

# ── 6. EVALUACION MLP EN TEST ──
prob_test <- as.numeric(predict(modelo, x_test))
pred_test <- ifelse(prob_test > 0.5, 1, 0)

matriz <- confusionMatrix(factor(pred_test, levels=c(0,1)),
                          factor(y_test, levels=c(0,1)), positive="1")
print(matriz)

roc_obj <- roc(y_test, prob_test)
cat("AUC-ROC MLP:", round(auc(roc_obj), 4), "\n")
plot(roc_obj, main = "Curva ROC - MLP")

pr <- pr.curve(scores.class0 = prob_test[y_test==1],
               scores.class1 = prob_test[y_test==0], curve = TRUE)
cat("AUPRC MLP:", round(pr$auc.integral, 4), "\n")
plot(pr, main = "Curva Precision-Recall - MLP")

# ── 7. COMPARATIVA 1: LOGIT vs MLP ──
cat("\n===== COMPARATIVA LOGIT vs MLP =====\n")
cat("AUC-ROC Logit:", round(auc(roc_logit), 4), "\n")
cat("AUC-ROC MLP:  ", round(auc(roc_obj), 4), "\n")
cat("Mejora MLP:    ",
    round((auc(roc_obj) - auc(roc_logit)) / auc(roc_logit) * 100, 2),
    "%\n")

# ── 8. COMPARATIVA 2: CON vs SIN FEATURES HISTORICAS (COLD-START) ──
x_test_cold <- x_test
x_test_cold[, cols_historicas] <- 0
prob_cold <- as.numeric(predict(modelo, x_test_cold))
roc_cold <- roc(y_test, prob_cold)

cat("\n===== COMPARATIVA COLD-START =====\n")
cat("AUC-ROC (features completas):", round(auc(roc_obj), 4), "\n")
cat("AUC-ROC (cold-start):        ", round(auc(roc_cold), 4), "\n")
cat("Degradacion:",
    round((auc(roc_obj) - auc(roc_cold)) / auc(roc_obj) * 100, 2), "%\n")

# ── 9. POR QUE ACCURACY NO SIRVE ──
pred_todo_normal <- rep(0, length(y_test))
acc <- mean(pred_todo_normal == y_test)
rec <- sum(pred_todo_normal==1 & y_test==1) / sum(y_test==1)
cat("\nSi predice todo Normal -> Accuracy:", round(acc*100,2),
    "% pero Recall:", round(rec*100,2), "%\n")

# ── 10. GUARDAR MODELO ──
dir.create("modelo", showWarnings = FALSE)
save(modelo, cols_historicas, file = "modelo/modelo_fraude.RData")

# ── 11. DEMO 3 TRANSACCIONES ──
idx_normal     <- which(y_test == 0)[1]
idx_sospechosa <- which(prob_test > 0.3 & prob_test < 0.7)[1]
idx_fraude     <- which(y_test == 1)[1]
nuevas <- x_test[c(idx_normal, idx_sospechosa, idx_fraude), ]
cat("Probabilidades MLP:", round(predict(modelo, nuevas), 4), "\n")
```

### 5.3 Output esperado
- `modelo/modelo_fraude.RData` — modelo entrenado + indice de cols historicas
- Consola: AUC-ROC logit vs MLP, comparativa cold-start, matriz de confusion
- Graficos: error iterativo, ROC, Precision-Recall

### 5.4 Resultados esperados (estimados)

| Metrica                  | Logit (baseline) | MLP (modelo) |
|--------------------------|------------------|--------------|
| AUC-ROC (features comp.) | ~0.78 - 0.82     | ~0.88 - 0.93 |
| AUC-ROC (cold-start)     | ~0.70 - 0.75     | ~0.78 - 0.85 |
| Recall                    | ~0.75 - 0.80     | ~0.85 - 0.92 |
| F1-Score                 | ~0.65 - 0.72     | ~0.75 - 0.85 |

---

## 6. SCRIPT 03: Shiny App con UI Sencilla (`03_app.R`)

### 6.1 Objetivo
Formulario web **sencillo y sin terminal** para ingresar nuevas transacciones,
predecir fraude en tiempo real y mostrar resultado visual.

### 6.2 Principios de UI sencilla
- **NO requiere RStudio ni terminal** — se lanza con doble clic
- Layout de una sola pagina (sin sidebar complejo)
- Campos agrupados logicamente: datos transaccion / historial
- Resultado visual: semaforo de colores + score numerico
- Tabla de ultimas predicciones en la sesion

### 6.3 Estructura de la app

```r
# ── 1. LIBRERIAS ──
library(shiny); library(shinydashboard)

# ── 2. CARGAR MODELO Y PREPROCESADOR ──
load("modelo/modelo_fraude.RData")
load("data/preprocesador.RData")

# ── 3. UI: FORMULARIO SENCILLO ──
ui <- fluidPage(
  titlePanel("Deteccion de Fraude — Lead.AI v2"),

  sidebarLayout(
    sidebarPanel(
      width = 4,

      h4("Datos de la Transaccion"),

      sliderInput("transaction_hour", "Hora del dia",
                  min = 0, max = 23, value = 14),

      selectInput("transaction_day_of_week", "Dia de la semana",
                  choices = c("Lunes"=1, "Martes"=2, "Miercoles"=3,
                              "Jueves"=4, "Viernes"=5, "Sabado"=6,
                              "Domingo"=0)),

      numericInput("transaction_amount", "Monto transaccion",
                   value = 500, min = 0),

      selectInput("merchant_category", "Categoria de comerciante",
                  choices = c("gambling","online_services","retail",
                              "travel","food","entertainment")),

      selectInput("transaction_type", "Tipo de transaccion",
                  choices = c("online","pos","atm")),

      selectInput("device_type", "Tipo de dispositivo",
                  choices = c("mobile","desktop","tablet")),

      selectInput("transaction_country", "Pais",
                  choices = c("US","CA","UK","AU","DE","FR","other")),

      selectInput("geo_location_region", "Region geografica",
                  choices = c("North America","Europe","Asia Pacific",
                              "Latin America","Africa","Middle East")),

      checkboxInput("is_international", "Es internacional", value = FALSE),
      checkboxInput("is_weekend", "Es fin de semana", value = FALSE),
      checkboxInput("is_high_risk_merchant_category",
                    "Categoria de alto riesgo", value = FALSE),

      hr(),
      checkboxInput("tiene_historial",
                    "Cliente tiene historial?", value = FALSE),

      conditionalPanel(
        "input.tiene_historial == true",
        h4("Historial del Cliente"),
        numericInput("account_age_days", "Antiguedad cuenta (dias)",
                     value = 365, min = 0),
        numericInput("previous_chargebacks", "Chargebacks previos",
                     value = 0, min = 0),
        numericInput("customer_total_transactions_30d",
                     "Transacciones ultimos 30 dias", value = 10, min = 0),
        sliderInput("customer_risk_score", "Score de riesgo del cliente",
                    min = 0, max = 1, value = 0.5, step = 0.01),
        numericInput("avg_transaction_amount_30d_customer",
                     "Promedio monto 30dias", value = 300, min = 0),
        numericInput("transaction_velocity_1h",
                     "Velocidad 1h", value = 0, min = 0),
        numericInput("transaction_velocity_24h",
                     "Velocidad 24h", value = 2, min = 0)
      ),

      hr(),
      actionButton("predecir", "Predecir Fraude",
                   class = "btn-primary btn-lg")
    ),

    mainPanel(
      width = 8,
      h4("Resultado de la prediccion"),
      plotOutput("semaforo", height = "150px"),
      br(),
      verbatimTextOutput("resultado_texto"),
      br(),
      h4("Historial de predicciones (esta sesion)"),
      tableOutput("historial")
    )
  )
)

# ── 4. SERVER: LOGICA DE PREDICCION ──
server <- function(input, output, session) {
  historial <- reactiveVal(data.frame(
    Hora = character(), Monto = numeric(),
    Score = numeric(), Riesgo = character(),
    stringsAsFactors = FALSE
  ))

  observeEvent(input$predecir, {
    # Construir dataframe con mismo formato que el training
    input_df <- data.frame(
      transaction_hour = input$transaction_hour,
      account_age_days = ifelse(input$tiene_historial,
                                 input$account_age_days, 0),
      previous_chargebacks = ifelse(input$tiene_historial,
                                    input$previous_chargebacks, 0),
      is_international = as.numeric(input$is_international),
      is_high_risk_merchant_category =
        as.numeric(input$is_high_risk_merchant_category),
      is_weekend = as.numeric(input$is_weekend),
      customer_total_transactions_30d = ifelse(input$tiene_historial,
          input$customer_total_transactions_30d, 0),
      customer_risk_score = ifelse(input$tiene_historial,
          input$customer_risk_score, 0.5),
      transaction_amount = input$transaction_amount,
      avg_transaction_amount_30d_customer = ifelse(input$tiene_historial,
          input$avg_transaction_amount_30d_customer, 0),
      transaction_velocity_1h = ifelse(input$tiene_historial,
          input$transaction_velocity_1h, 0),
      transaction_velocity_24h = ifelse(input$tiene_historial,
          input$transaction_velocity_24h, 0),
      merchant_category = input$merchant_category,
      transaction_country = input$transaction_country,
      device_type = input$device_type,
      transaction_type = input$transaction_type,
      geo_location_region = input$geo_location_region,
      transaction_day_of_week = input$transaction_day_of_week
    )

    # Aplicar one-hot encoding (mismo dummies del preprocesamiento)
    ohe <- predict(dummies, input_df)
    input_final <- cbind(input_df[, numericas], ohe)
    # Escalar numericas
    input_final[, numericas] <- predict(scaler, input_final)
    # Reordenar columnas para matchear el orden del training
    input_final <- input_final[, colnames(X_train)]

    # Predecir
    score <- as.numeric(predict(modelo, as.matrix(input_final)))

    # Determinar nivel de riesgo
    if (score > 0.7) {
      color <- "red";    texto <- "ALTO RIESGO DE FRAUDE"
      riesgo <- "ALTO"
    } else if (score > 0.3) {
      color <- "yellow"; texto <- "RIESGO MODERADO - Revisar"
      riesgo <- "MODERADO"
    } else {
      color <- "green";  texto <- "TRANSACCION NORMAL"
      riesgo <- "BAJO"
    }

    # Output: semaforo visual
    output$semaforo <- renderPlot({
      plot(1, type="n", xlim=c(0,1), ylim=c(0,1),
           axes=FALSE, xlab="", ylab="")
      rect(0, 0, 1, 1, col=color, border=NA)
      text(0.5, 0.5,
           paste0(texto, "\nProbabilidad: ", round(score*100, 1), "%"),
           cex=1.6, font=2)
    })

    # Output: texto detallado
    output$resultado_texto <- renderText({
      paste0(
        "========================================\n",
        " Score de fraude: ", round(score*100, 2), "%\n",
        " Nivel de riesgo: ", riesgo, "\n",
        " Historial: ", ifelse(input$tiene_historial, "SI","NO"), "\n",
        "========================================"
      )
    })

    # Actualizar historial
    nueva_fila <- data.frame(
      Hora = paste(input$transaction_hour, "h"),
      Monto = input$transaction_amount,
      Score = round(score*100, 1),
      Riesgo = riesgo,
      stringsAsFactors = FALSE
    )
    historial(rbind(historial(), nueva_fila))
    output$historial <- renderTable(historial())
  })
}

shinyApp(ui = ui, server = server)
```

### 6.4 Output visual: semaforo

| Score        | Color   | Mensaje                        |
|--------------|---------|--------------------------------|
| > 0.7       | Rojo    | ALTO RIESGO DE FRAUDE          |
| 0.3 - 0.7   | Amarillo| RIESGO MODERADO - Revisar      |
| < 0.3       | Verde   | TRANSACCION NORMAL             |

### 6.5 Launcher sin terminal (bonus)

Para no lidiar con el terminal, se puede crear un archivo `run_app.bat`:

```bat
@echo off
cd /d "C:\Users\HP VICTUS\Documents\R-Predic"
Rscript -e "shiny::runApp('03_app.R', launch.browser=TRUE)"
pause
```

Doble clic en `run_app.bat` abre la app en el navegador automaticamente.

---

## 7. CRONOGRAMA DE EJECUCION

| Paso | Script                    | Que hace                          | Minutos est. |
|------|---------------------------|-----------------------------------|--------------|
| 1    | Crear `01_preprocesamiento.R` | Script completo de preprocessing  | 10           |
| 2    | Ejecutar `01_preprocesamiento.R` | Genera 6 CSVs + preprocesador.RData | 2       |
| 3    | Verificar outputs          | Revisar dimensiones y balance      | 2            |
| 4    | Crear `02_red_neuronal.R`  | Script de entrenamiento + logit   | 15           |
| 5    | Ejecutar `02_red_neuronal.R` | Entrena MLP + logit baseline     | 5-10         |
| 6    | Revisar metricas           | AUC-ROC > 0.85? Recall > 0.80?    | 3            |
| 7    | Crear `03_app.R`           | Shiny app con UI sencilla         | 15           |
| 8    | Probar Shiny               | Doble clic en `run_app.bat`       | 5            |
| 9    | Ajustes finales            | Bug fixes, UI polish              | 5            |
| **Total** |                       |                                   | **~70 min**  |

---

## 8. PAQUETES R REQUERIDOS

| Paquete        | Estado      | Para que                                  |
|----------------|-------------|-------------------------------------------|
| `RSNNS`        | Instalado   | Red neuronal (mlp)                        |
| `caret`        | Verificar   | preProcess, confusionMatrix, dummyVars    |
| `pROC`         | Verificar   | Curva ROC + AUC                           |
| `PRROC`        | Verificar   | Curva Precision-Recall + AUPRC            |
| `tidyverse`    | Verificar   | read.csv, select, mutate                  |
| `shiny`        | Instalado   | App web                                   |
| `shinydashboard`| Instalado  | (opcional, puede usar fluidPage simple)  |

**A verificar antes de ejecutar:**
```r
paquetes <- c("caret", "pROC", "PRROC", "tidyverse")
for (p in paquetes) {
  if (!requireNamespace(p, quietly=TRUE)) install.packages(p)
}
```

---

## 9. CRITERIOS DE EXITO

### 9.1 Metricas objetivo

| Metrica                          | Logit (min) | MLP (min) | MLP (ideal) |
|----------------------------------|-------------|-----------|-------------|
| AUC-ROC (features completas)     | > 0.75      | > 0.85    | > 0.95      |
| AUC-ROC (cold-start)             | > 0.65      | > 0.75    | > 0.85      |
| Recall (fraudes detectados)      | > 0.70      | > 0.80    | > 0.90      |
| Precision                         | > 0.55      | > 0.65    | > 0.80      |
| F1-Score                         | > 0.60      | > 0.70    | > 0.85      |
| Degradacion cold-start           | —           | < 15%     | < 10%       |

### 9.2 Entregables academicos

- [ ] `01_preprocesamiento.R` — documentado con comentarios
- [ ] `02_red_neuronal.R` — documentado con comentarios
- [ ] `03_app.R` — Shiny app funcional
- [ ] `run_app.bat` — launcher sin terminal
- [ ] `modelo/modelo_fraude.RData` — modelo entrenado
- [ ] `data/preprocesador.RData` — preprocesador para Shiny
- [ ] Plan documentado (este archivo)

---

## 10. RIESGOS Y MITIGACIONES

| Riesgo                              | Probabilidad | Mitigacion                          |
|-------------------------------------|--------------|-------------------------------------|
| RSNNS no converge con 30+ features | Baja         | Reducir size a c(32,16)            |
| One-hot genera demasiadas columnas | Media        | fullRank=TRUE evita colineales     |
| AUPRC muy bajo (dataset desbalance)| Media        | Sobremuestreo + reportar F1        |
| Shiny: mismatch de columnas        | Media        | Guardar orden en preprocesador.RData |
| Feature dropout no ayuda cold-start| Baja         | Aumentar % augmentation a 40-50%   |
| Logit da AUC similar a MLP         | Baja         | Documentar como hallazgo academico |

---

## 11. JUSTIFICACION ACADEMICA

### ¿Por que 1.5% de tasa de fraude?

- **Realista:** Segun Nilson Report 2023 y Juniper Research 2023, las tasas
  tipicas en e-commerce y fintech oscilan entre 1% y 3%. 1.5% cae justo en
  el medio del rango empirico.
- **Suficiente señal:** 1,500 fraudes en 100K filas es suficiente para
  entrenar una red neuronal. El problema critico empieza con tasas < 0.1%
  (~100 fraudes), como el dataset creditcard.csv (0.17%).
- **Desbalance manejable:** Razon 66:1 es significativa pero el
  sobremuestreo la reduce a ~1:1 en train.

### ¿Por que incluir baseline de regresion logistica?

- **Valor academico:** Demuestra que la red neuronal captura patrones no
  lineales que el logit no puede.
- **Comparacion justa:** Mismo preprocesamiento, mismo train, mismo test.
  La unica variable es el modelo.
- **Resultado esperado:** MLP supera al logit en AUC-ROC por ~0.10 puntos,
  especialmente en cold-start donde las interacciones no lineales importan.

### ¿Por que RSNNS y no keras/tensorflow?

- keras y tensorflow NO estan instalados y requieren Python backend
- RSNNS ya esta instalado y usa motor C++ nativo (SNNS de Stuttgart)
- Para un MLP de 3 capas ocultas, RSNNS es suficiente
- Evita dependencia de Python en el entorno R

### ¿Por que feature dropout via data augmentation?

- RSNNS no tiene capa Dropout nativa (como keras si la tiene)
- La alternativa es generar copias de las filas de training con las features
  historicas en cero, forzando a la red a aprender a predecir tambien sin
  historial
- Tecnica academica valida y documentable en el reporte

### ¿Por que UI con Shiny y no terminal?

- **Usabilidad:** El usuario final no necesita saber R ni terminal
- **Visualizacion inmediata:** Semaforo de colores es mas intuitivo que texto
- **Interactividad:** Permite probar escenarios rapidamente
- **Historial de sesion:** Tabla acumula predicciones para comparar

---

## 12. RESUMEN EJECUTIVO

1. **Dataset:** leadai_fraud_v2.csv (100K filas, 21 cols, 1.5% fraude, realista)
2. **Arquitectura:** MLP (input → 64 → 32 → 16 → 1 sigmoid) con RSNNS
3. **Innovacion 1:** Feature dropout por data augmentation para cold-start
4. **Innovacion 2:** Baseline de regresion logistica para comparacion academica
5. **Entregable:** 3 scripts R + Shiny app con UI sencilla + launcher .bat
6. **Sin terminal:** Doble clic en `run_app.bat` abre la app en el navegador
7. **Tiempo estimado:** ~70 minutos de ejecucion completa

---

*Documento generado: 2026-07-15*
*Proyecto: R-Predic — Deteccion de fraude con red neuronal + UI sencilla*
