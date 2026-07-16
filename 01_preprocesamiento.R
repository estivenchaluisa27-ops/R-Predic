# ============================================================
# 01_preprocesamiento.R
# Preprocesamiento de leadai_fraud_v2.csv (100K x 21)
# v2: Elimina 5 vars ruido + feature engineering
# Output: 6 CSVs (train/val/test) + preprocesador.RData
# ============================================================

# ── 1. SETUP ──
library(tidyverse)
library(caret)

setwd("C:/Users/HP VICTUS/Documents/R-Predic")
set.seed(42)

# ── 2. CARGAR DATOS ──
cat("=== CARGANDO DATOS ===\n")
df <- read.csv("leadai_fraud_v2.csv", stringsAsFactors = FALSE)
cat("Dimensiones:", dim(df), "\n")
cat("Valores nulos:", sum(is.na(df)), "\n\n")

# ── 3. ELIMINAR IDs ──
cat("=== ELIMINANDO IDs ===\n")
df <- df %>% select(-transaction_id, -customer_id)
cat("Columnas despues de drop IDs:", ncol(df), "\n\n")

# ── 4. VERIFICAR TARGET ──
cat("=== BALANCE DE CLASES ===\n")
cat("Normal (0):", sum(df$risk_label == 0), "\n")
cat("Fraude (1):", sum(df$risk_label == 1), "\n")
cat("Tasa de fraude:", round(mean(df$risk_label) * 100, 2), "%\n\n")

# ── 5. ELIMINAR VARIABLES DE RUIDO ──
# Justificacion EDA: cor ≈ 0, KS p > 0.6, sin senial predictiva
ruido <- c("account_age_days", "avg_transaction_amount_30d_customer",
           "customer_total_transactions_30d", "transaction_day_of_week",
           "is_weekend")
cat("=== ELIMINANDO VARIABLES DE RUIDO ===\n")
cat("Eliminadas:", paste(ruido, collapse = ", "), "\n")
df <- df %>% select(-all_of(ruido))
cat("Columnas restantes:", ncol(df), "\n\n")

# ── 6. FEATURE ENGINEERING ──
cat("=== FEATURE ENGINEERING ===\n")

df$risk_chargeback_int <- df$customer_risk_score * df$previous_chargebacks

df$is_high_risk_hour <- as.integer(df$transaction_hour %in% c(0, 1, 2, 3, 4, 23))
cat("Features creadas:\n")
cat("  risk_chargeback_int = customer_risk_score * previous_chargebacks\n")
cat("  is_high_risk_hour = 1 si hour en {0,1,2,3,4,23}\n\n")

# ── 6b. LOG-TRANSFORM transaction_amount ──
# Justificacion: media (730) >> mediana (484), max 15000. Sesgo fuerte.
# log1p comprime la cola larga sin perder los outliers como senal.
df$transaction_amount <- log1p(df$transaction_amount)
log_aplicado <- TRUE
cat("log1p aplicado a transaction_amount\n")
cat(sprintf("  Antes: media=%.2f, mediana=%.2f, max=%.0f\n",
            mean(exp(df$transaction_amount) - 1),
            median(exp(df$transaction_amount) - 1),
            max(exp(df$transaction_amount) - 1)))
cat(sprintf("  Despues: media=%.4f, mediana=%.4f, max=%.4f\n\n",
            mean(df$transaction_amount),
            median(df$transaction_amount),
            max(df$transaction_amount)))

# ── 7. GUARDAR ORIGINALES PARA ANALISIS POST-ENTRENAMIENTO ──
original_chargebacks <- df$previous_chargebacks

# ── 8. ONE-HOT ENCODING CATEGORICAS ──
cat("=== ONE-HOT ENCODING ===\n")
categoricas <- c("merchant_category", "transaction_country", "device_type",
                 "transaction_type", "geo_location_region")

# Guardar niveles originales para Shiny
niveles_categoricas <- lapply(categoricas, function(col) {
  unique(df[[col]])
})
names(niveles_categoricas) <- categoricas

dummies <- dummyVars(~ ., data = df[, categoricas, drop = FALSE],
                     fullRank = TRUE)
ohe <- predict(dummies, df)
cat("One-hot genera", ncol(ohe), "columnas dummy\n")

# Reemplazar categoricas por dummies
df <- cbind(df %>% select(-all_of(categoricas)), ohe)
cat("Dimensiones despues de OHE:", dim(df), "\n\n")

# ── 9. ESCALADO NUMERICAS (solo continuas, no binarias) ──
cat("=== ESCALADO NUMERICAS ===\n")
numericas <- c("transaction_hour", "previous_chargebacks",
               "customer_risk_score", "transaction_amount",
               "transaction_velocity_1h", "transaction_velocity_24h",
               "risk_chargeback_int")

scaler <- preProcess(df[, numericas, drop = FALSE],
                     method = c("center", "scale"))
df[, numericas] <- predict(scaler, df[, numericas, drop = FALSE])
cat("Numericas escaladas:", length(numericas), "columnas\n")
cat("Media post-scalado (deberia ser ~0):",
    round(mean(df$transaction_hour), 6), "\n\n")

# ── 10. GUARDAR PREPROCESADOR PARA SHINY ──
dir.create("data", showWarnings = FALSE)
colnames_train <- colnames(df %>% select(-risk_label))
save(scaler, dummies, numericas, categoricas, niveles_categoricas,
     colnames_train, log_aplicado,
     file = "data/preprocesador.RData")
cat("Preprocesador guardado en data/preprocesador.RData\n")
cat("Features totales:", length(colnames_train), "\n\n")

# ── 11. SPLIT 70/15/15 ESTRATIFICADO MANUAL ──
cat("=== SPLIT 70/15/15 (estratificado manual) ===\n")

# Crear estratos por risk_label + bucket de chargebacks
df$strata <- factor(paste0(df$risk_label, "_",
                            pmin(df$previous_chargebacks, 4)))

set.seed(123)
train_idx <- c(); val_idx <- c(); test_idx <- c()
for (s in levels(df$strata)) {
  idx <- which(df$strata == s)
  n <- length(idx)
  n_train <- max(1, round(n * 0.70))
  n_val   <- max(1, round(n * 0.15))
  perm    <- sample(idx)
  train_idx <- c(train_idx, perm[1:n_train])
  val_idx   <- c(val_idx, perm[(n_train+1):(n_train+n_val)])
  test_idx  <- c(test_idx, perm[(n_train+n_val+1):n])
}

train <- df[train_idx, ]
val   <- df[val_idx,   ]
test  <- df[test_idx,  ]

# Eliminar variable auxiliar
df$strata <- NULL
train$strata <- NULL; val$strata <- NULL; test$strata <- NULL

# Guardar test original (con chargebacks sin escalar) para analisis
write.csv(data.frame(previous_chargebacks = original_chargebacks[test_idx],
                     risk_label = test$risk_label),
          "data/test_original.csv", row.names = FALSE)

cat("Train:", nrow(train), "| Normales:", sum(train$risk_label==0),
    "| Fraudes:", sum(train$risk_label==1), "\n")
cat("Val:  ", nrow(val),   "| Normales:", sum(val$risk_label==0),
    "| Fraudes:", sum(val$risk_label==1), "\n")
cat("Test: ", nrow(test),  "| Normales:", sum(test$risk_label==0),
    "| Fraudes:", sum(test$risk_label==1), "\n\n")

# ── 12. BALANCEO MODERADO EN TRAIN (target ~10% fraude) ──
cat("=== BALANCEO MODERADO ===\n")
fraudes  <- which(train$risk_label == 1)
normales <- which(train$risk_label == 0)
n_fraudes  <- length(fraudes)
n_normales <- length(normales)
cat("Antes -> Normales:", n_normales, "| Fraudes:", n_fraudes,
    sprintf("(%.2f%%)", n_fraudes/(n_normales+n_fraudes)*100), "\n")

n_fraudes_deseados <- floor(n_normales / 9)
repeticiones <- max(1, floor(n_fraudes_deseados / n_fraudes) - 1)
cat("Repeticiones de fraudes:", repeticiones,
    sprintf("(target ~%d fraudes)", n_fraudes_deseados), "\n")

X_extra <- do.call(rbind, lapply(1:repeticiones,
                                  function(i) train[fraudes, ]))
train_bal <- rbind(train, X_extra)

cat("Despues -> Normales:", sum(train_bal$risk_label==0),
    "| Fraudes:", sum(train_bal$risk_label==1),
    sprintf("(%.1f%%)", mean(train_bal$risk_label==1)*100), "\n")
cat("Total train balanceado:", nrow(train_bal), "\n\n")

# ── 13. EXPORT 6 CSVs ──
cat("=== EXPORTANDO CSVs ===\n")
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

cat("X_train:", dim(X_train), "\n")
cat("y_train:", length(y_train), "\n")
cat("X_val:  ", dim(X_val),   "\n")
cat("X_test: ", dim(X_test),  "\n\n")

# ── 14. GRAFICO ANTES vs DESPUES ──
cat("=== GENERANDO GRAFICO ===\n")
png("data/balanceo_antes_despues.png", width = 1000, height = 500)
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))
barplot(c(n_normales, n_fraudes), names.arg = c("Normal", "Fraud"),
        col = c("#2D9596", "#FF7B54"),
        main = "ANTES del balanceo",
        ylim = c(0, n_normales * 1.15), las = 1)
barplot(c(sum(train_bal$risk_label == 0), sum(train_bal$risk_label == 1)),
        names.arg = c("Normal", "Fraud"),
        col = c("#2D9596", "#FF7B54"),
        main = "DESPUES del balanceo",
        ylim = c(0, n_normales * 1.15), las = 1)
dev.off()
cat("Grafico guardado en data/balanceo_antes_despues.png\n\n")

cat("=== PREPROCESAMIENTO COMPLETADO ===\n")
cat("Outputs:\n")
cat("  data/X_train.csv  data/y_train.csv\n")
cat("  data/X_val.csv    data/y_val.csv\n")
cat("  data/X_test.csv   data/y_test.csv\n")
cat("  data/preprocesador.RData\n")
cat("  data/balanceo_antes_despues.png\n")
