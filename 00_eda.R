# ============================================================
# 00_eda.R
# Analisis Exploratorio de Datos (EDA) — Lead.AI Fraud v2
# Output: CSV con tabla de decisiones -> data/
# ============================================================

# ── 1. SETUP ──
library(tidyverse)

setwd("C:/Users/HP VICTUS/Documents/R-Predic")
set.seed(42)

# ── 2. CARGAR DATOS ──
cat("========================================\n")
cat("  ANALISIS EXPLORATORIO DE DATOS (EDA)\n")
cat("========================================\n\n")

cat("=== 1. RESUMEN GENERAL ===\n")
df <- read.csv("leadai_fraud_v2.csv", stringsAsFactors = FALSE)
cat("Dimensiones:", nrow(df), "filas x", ncol(df), "columnas\n")
cat("Valores nulos:", sum(is.na(df)), "\n")
cat("Tipos de datos:\n")
print(sapply(df, class))
cat("\n")

# Identificar tipos
target_col <- "risk_label"
id_cols <- c("transaction_id", "customer_id")
cat_cols <- c("merchant_category", "transaction_country", "device_type",
              "transaction_type", "geo_location_region")
num_cols <- setdiff(colnames(df), c(id_cols, cat_cols, target_col))
cat("Columnas numericas:", length(num_cols), "\n")
cat("Columnas categoricas:", length(cat_cols), "\n\n")

# ── 3. BALANCE DE CLASES ──
cat("=== 2. BALANCE DE CLASES ===\n")
n_fraude <- sum(df[[target_col]] == 1)
n_normal <- sum(df[[target_col]] == 0)
cat(sprintf("  Normal (0): %d (%.2f%%)\n", n_normal, n_normal/nrow(df)*100))
cat(sprintf("  Fraude (1): %d (%.2f%%)\n", n_fraude, n_fraude/nrow(df)*100))
cat("  Ratio normal:fraude = 1:", round(n_normal/n_fraude, 1), "\n\n")

# ── 4. DICCIONARIO DE VARIABLES ──
cat("=== 3. DICCIONARIO DE VARIABLES ===\n")
diccionario <- data.frame(
  variable = c(
    "transaction_id", "customer_id",
    "transaction_hour", "transaction_day_of_week",
    "account_age_days", "previous_chargebacks",
    "merchant_category", "transaction_country",
    "device_type", "transaction_type",
    "geo_location_region", "is_international",
    "is_high_risk_merchant_category", "is_weekend",
    "customer_total_transactions_30d", "customer_risk_score",
    "transaction_amount",
    "avg_transaction_amount_30d_customer",
    "transaction_velocity_1h", "transaction_velocity_24h",
    "risk_label"
  ),
  tipo_dato = c(
    "character", "character",
    "integer", "integer",
    "integer", "integer",
    "character", "character",
    "character", "character",
    "character", "binary (0/1)",
    "binary (0/1)", "binary (0/1)",
    "integer", "numeric",
    "numeric", "numeric",
    "integer", "integer",
    "binary (0/1)"
  ),
  rol = c(
    "ID", "ID",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "feature", "feature",
    "TARGET"
  ),
  descripcion = c(
    "Identificador unico de la transaccion",
    "Identificador unico del cliente",
    "Hora del dia en que ocurrio la transaccion (0-23)",
    "Dia de la semana (0=lunes ... 6=domingo)",
    "Antiguedad de la cuenta del cliente en dias",
    "Numero de contracargos previos del cliente",
    "Categoria del comercio donde se realizo la transaccion",
    "Pais donde se origino la transaccion",
    "Dispositivo utilizado para realizar la transaccion",
    "Modalidad de la transaccion",
    "Region geografica del cliente",
    "1 si la transaccion cruza fronteras internacionales",
    "1 si el comercio pertenece a una categoria de alto riesgo",
    "1 si la transaccion ocurrio en sabado o domingo",
    "Total de transacciones del cliente en los ultimos 30 dias",
    "Puntuacion de riesgo del cliente (escala continua)",
    "Monto de la transaccion en USD",
    "Monto promedio de transacciones del cliente en los ultimos 30 dias",
    "Numero de transacciones del cliente en la ultima hora",
    "Numero de transacciones del cliente en las ultimas 24 horas",
    "Variable objetivo: 1=fraude, 0=transaccion normal"
  ),
  valores_posibles = c(
    "UUID unico por fila",
    "UUID unico por cliente",
    "0, 1, 2, ..., 23",
    "0 (lunes), 1, 2, 3, 4, 5, 6 (domingo)",
    "Entero positivo (ej: 0 a ~3650 dias / 10 anios)",
    "Entero no negativo (0, 1, 2, 3, 4, 5+)",
    "gambling, luxury_goods, travel, online_services, electronics, restaurant, fashion, fuel, grocery, digital_subscriptions",
    "US, UK, CA, AU, DE, FR, BR, MX, IN, JP (y otros)",
    "mobile, desktop, tablet, wearable",
    "online, pos, atm, contactless",
    "North America, Europe, Asia Pacific, Latin America, Africa, Middle East",
    "0 = domestica, 1 = internacional",
    "0 = bajo riesgo, 1 = alto riesgo",
    "0 = dia laboral, 1 = fin de semana",
    "Entero no negativo (tipicamente 1-30)",
    "Continuo no negativo (tipicamente 0-5, puede superar 3 en perfiles de riesgo alto)",
    "Continuo positivo en USD (ej: $1 a $10,000+)",
    "Continuo positivo en USD",
    "Entero no negativo (0, 1, 2, 3+)",
    "Entero no negativo (0, 1, 2, ..., 30+)",
    "0 = transaccion legitima, 1 = fraude confirmado"
  ),
  stringsAsFactors = FALSE
)
print(diccionario[, c("variable", "tipo_dato", "rol", "descripcion")],
      row.names = FALSE)
cat("\n")
write.csv(diccionario, "data/diccionario_variables.csv", row.names = FALSE)
cat("-> Guardado: data/diccionario_variables.csv\n\n")

# ── 5. CORRELACION CON TARGET ──
cat("=== 4. CORRELACION DE PEARSON CON risk_label ===\n")
nums <- df[, sapply(df, is.numeric)]
nums <- nums[, !(colnames(nums) %in% c(target_col))]
cor_target <- cor(nums, df[[target_col]], use = "complete.obs")
cor_df <- data.frame(
  variable = rownames(cor_target),
  correlacion = round(as.numeric(cor_target), 4),
  abs_correlacion = round(abs(as.numeric(cor_target)), 4)
)
cor_df <- cor_df[order(-cor_df$abs_correlacion), ]
print(cor_df, row.names = FALSE)
dir.create("data", showWarnings = FALSE)
write.csv(cor_df, "data/eda_correlaciones.csv", row.names = FALSE)
cat("-> Guardado: data/eda_correlaciones.csv\n\n")

# ── 5. TEST KOLMOGOROV-SMIRNOV ──
cat("=== 4. TEST KOLMOGOROV-SMIRNOV (fraude vs normal) ===\n")
ks_results <- data.frame()
for (col in colnames(nums)) {
  x0 <- nums[df[[target_col]] == 0, col]
  x1 <- nums[df[[target_col]] == 1, col]
  ks <- ks.test(x0, x1, alternative = "two.sided")
  med0 <- median(x0, na.rm = TRUE)
  med1 <- median(x1, na.rm = TRUE)
  ks_results <- rbind(ks_results, data.frame(
    variable = col,
    ks_stat = round(ks$statistic, 4),
    ks_p_value = format.pval(ks$p.value, digits = 4),
    mediana_normal = round(med0, 4),
    mediana_fraude = round(med1, 4),
    senial = ifelse(ks$p.value < 0.05, "SI", "NO"),
    stringsAsFactors = FALSE
  ))
}
ks_results <- ks_results[order(ks_results$ks_stat, decreasing = TRUE), ]
print(ks_results, row.names = FALSE)
write.csv(ks_results, "data/eda_ks_tests.csv", row.names = FALSE)
cat("-> Guardado: data/eda_ks_tests.csv\n\n")

# ── 7. ANALISIS DE OUTLIERS (DATOS ATIPICOS) ──
cat("=== 6. ANALISIS DE OUTLIERS (metodo IQR y z-score) ===\n")
vars_outlier <- c("transaction_amount", "transaction_velocity_1h",
                  "transaction_velocity_24h", "customer_risk_score",
                  "previous_chargebacks", "account_age_days",
                  "customer_total_transactions_30d",
                  "avg_transaction_amount_30d_customer")

outlier_df <- data.frame()
for (col in vars_outlier) {
  x <- df[[col]]
  q1  <- quantile(x, 0.25, na.rm = TRUE)
  q3  <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  lim_inf <- q1 - 1.5 * iqr
  lim_sup <- q3 + 1.5 * iqr
  n_outlier_iqr <- sum(x < lim_inf | x > lim_sup, na.rm = TRUE)
  pct_outlier   <- round(n_outlier_iqr / length(x) * 100, 2)

  z <- (x - mean(x, na.rm=TRUE)) / sd(x, na.rm=TRUE)
  n_outlier_z <- sum(abs(z) > 3, na.rm = TRUE)

  outlier_df <- rbind(outlier_df, data.frame(
    variable      = col,
    min           = round(min(x, na.rm=TRUE), 2),
    p25           = round(q1, 2),
    mediana       = round(median(x, na.rm=TRUE), 2),
    media         = round(mean(x, na.rm=TRUE), 2),
    p75           = round(q3, 2),
    max           = round(max(x, na.rm=TRUE), 2),
    n_outlier_IQR = n_outlier_iqr,
    pct_outlier   = pct_outlier,
    n_outlier_z3  = n_outlier_z,
    stringsAsFactors = FALSE
  ))
}
cat("\n")
print(outlier_df, row.names = FALSE)
write.csv(outlier_df, "data/eda_outliers.csv", row.names = FALSE)
cat("\n-> Guardado: data/eda_outliers.csv\n")

# Outliers en fraude vs. normal para la variable principal
cat("\n  -- Outliers en transaction_amount por clase --\n")
amt_normal <- df$transaction_amount[df$risk_label == 0]
amt_fraude <- df$transaction_amount[df$risk_label == 1]
cat(sprintf("  Maximo en normal: $%.2f | Maximo en fraude: $%.2f\n",
            max(amt_normal), max(amt_fraude)))
cat(sprintf("  P99 en normal:    $%.2f | P99 en fraude:    $%.2f\n",
            quantile(amt_normal, 0.99), quantile(amt_fraude, 0.99)))
cat("\n")

# Guardar boxplots a PNG
png("data/eda_boxplots_numericas.png", width = 1400, height = 700)
par(mfrow = c(2, 4), mar = c(5, 4, 4, 1))
for (col in vars_outlier) {
  boxplot(df[[col]] ~ df$risk_label,
          names = c("Normal", "Fraude"),
          col   = c("#2D9596", "#FF7B54"),
          main  = col,
          ylab  = "",
          outline = TRUE,
          outpch = 20, outcex = 0.3, outcol = "#888888")
}
dev.off()
cat("-> Guardado: data/eda_boxplots_numericas.png\n\n")

# ── 8. TASA DE FRAUDE POR CATEGORICA ──
cat("=== 7. TASA DE FRAUDE POR CATEGORIA ===\n")
tasas_list <- list()
for (col in cat_cols) {
  tbl <- prop.table(table(df[[col]], df[[target_col]]), 1) * 100
  cat(sprintf("\n--- %s ---\n", toupper(col)))
  print(round(tbl, 2))
  tdf <- as.data.frame(tbl)
  colnames(tdf) <- c("categoria", "risk_label", "porcentaje")
  tdf$variable <- col
  tdf <- tdf[tdf$risk_label == 1, c("variable", "categoria", "porcentaje")]
  tasas_list[[col]] <- tdf
}
tasas_df <- do.call(rbind, tasas_list)
tasas_df$porcentaje <- round(tasas_df$porcentaje, 2)
cat("\n")
write.csv(tasas_df, "data/eda_tasas_categoricas.csv", row.names = FALSE)
cat("-> Guardado: data/eda_tasas_categoricas.csv\n\n")

# ── 9. COLINEALIDAD ──
cat("=== 8. MATRIZ DE COLINEALIDAD (|r| > 0.5) ===\n")
cor_matrix <- cor(nums, use = "complete.obs")
colineales <- which(abs(cor_matrix) > 0.5 & abs(cor_matrix) < 1, arr.ind = TRUE)
if (nrow(colineales) > 0) {
  col_df <- data.frame()
  for (i in 1:nrow(colineales)) {
    r <- colineales[i, ]
    v1 <- rownames(cor_matrix)[r[1]]
    v2 <- colnames(cor_matrix)[r[2]]
    val <- cor_matrix[r[1], r[2]]
    if (v1 < v2) {
      col_df <- rbind(col_df, data.frame(
        var1 = v1, var2 = v2,
        correlacion = round(val, 4),
        stringsAsFactors = FALSE
      ))
    }
  }
  print(col_df, row.names = FALSE)
  write.csv(col_df, "data/eda_colinealidad.csv", row.names = FALSE)
} else {
  cat("  No se detecto colinealidad fuerte (|r| > 0.5)\n")
  write.csv(data.frame(), "data/eda_colinealidad.csv")
}
cat("-> Guardado: data/eda_colinealidad.csv\n\n")

# ── 10. ANALISIS COLD-START ──
cat("=== 9. ANALISIS COLD-START (fraudes sin features historicas) ===\n")
cols_hist <- c("previous_chargebacks", "customer_risk_score",
               "transaction_velocity_1h", "transaction_velocity_24h")
cond_cold <- df[[cols_hist[1]]] == 0
for (c in cols_hist[-1]) cond_cold <- cond_cold & df[[c]] == 0
cat(sprintf("  Filas con todas las historicas = 0: %d\n", sum(cond_cold)))
cat(sprintf("  Fraudes en ese subset:             %d\n",
            sum(df[[target_col]][cond_cold])))
cat(sprintf("  Fraudes fuera de ese subset:       %d\n",
            sum(df[[target_col]][!cond_cold])))
cat(sprintf("  %% de fraudes capturados con hist>0: %.2f%%\n\n",
            sum(df[[target_col]][!cond_cold]) / sum(df[[target_col]]) * 100))

# Desglose por variable individual
cat("  --- Desglose por variable ---\n")
for (col in cols_hist) {
  zero <- df[[col]] == 0
  n_f <- sum(df[[target_col]][zero])
  total_f <- sum(df[[target_col]])
  pct <- n_f / total_f * 100
  cat(sprintf("  %-40s -> %4d fraudes (%.1f%% del total)\n",
              sprintf("Fraudes con %s = 0:", col), n_f, pct))
}
cat("\n")

# Guardar analisis cold-start
cold_df <- data.frame(
  condicion = "todas_historicas_cero",
  total_filas = sum(cond_cold),
  total_fraudes = sum(df[[target_col]][cond_cold]),
  pct_fraudes_capturados = sum(df[[target_col]][!cond_cold]) /
    sum(df[[target_col]]) * 100,
  stringsAsFactors = FALSE
)
write.csv(cold_df, "data/eda_coldstart.csv", row.names = FALSE)
cat("-> Guardado: data/eda_coldstart.csv\n\n")

# ── 11. TABLA DE DECISIONES ──
cat("=== 10. TABLA RESUMEN DE DECISIONES ===\n")
decisiones <- data.frame(
  variable = c(
    "customer_risk_score", "previous_chargebacks",
    "transaction_velocity_1h", "transaction_velocity_24h",
    "transaction_amount", "merchant_category",
    "transaction_hour", "is_international",
    "is_high_risk_merchant_category", "transaction_type",
    "device_type", "transaction_country",
    "geo_location_region",
    "account_age_days", "avg_transaction_amount_30d_customer",
    "customer_total_transactions_30d", "transaction_day_of_week",
    "is_weekend"
  ),
  tipo = c(
    "numerica", "numerica",
    "numerica", "numerica",
    "numerica", "categorica",
    "numerica", "binaria",
    "binaria", "categorica",
    "categorica", "categorica",
    "categorica",
    "numerica", "numerica",
    "numerica", "categorica",
    "binaria"
  ),
  decision = c(
    "mantener", "mantener",
    "mantener", "mantener",
    "mantener", "mantener",
    "mantener", "mantener",
    "mantener", "mantener",
    "mantener", "mantener",
    "mantener",
    "eliminar", "eliminar",
    "eliminar", "eliminar",
    "eliminar"
  ),
  justificacion = c(
    "Cor=0.358, captura 99.5% fraudes",
    "Cor=0.302, captura 99.5% fraudes, colineal con risk_score (r=0.671)",
    "Cor=0.138, KS p<0.001, mediana 2.5x mayor en fraude",
    "Cor=0.131, KS p<0.001, mediana 1.75x mayor en fraude",
    "Cor=0.099, KS p<0.001, mediana 2x mayor en fraude, relacion no-lineal",
    "Gambling/luxury/travel 2.7-2.9% vs fuel/grocery 0.6%",
    "Relacion no-monotonica: 0-4am 3% fraude vs dia 1%",
    "Tasa fraude 2.77% internacional vs 0.65% domestico",
    "Tasa fraude 1.87% alto riesgo vs 1.36% normal",
    "Online 2.19% vs POS 1.2%",
    "Wearable 2.33% vs otros ~1.5%",
    "UK/AU/CA ~2.2% vs US ~0.97%",
    "Africa/SA ~3% vs Asia/N.America ~1.3%",
    "Cor=-0.011, distribucion identica (p=0.66)",
    "Cor=0.001, KS p=0.66, sin senial predictiva",
    "Cor=0.003, KS p=0.72, ruido puro",
    "Variacion marginal 1.23-1.91%, sin patron",
    "Cor=0.019, redundante con day_of_week, sin senial"
  ),
  stringsAsFactors = FALSE
)
print(decisiones, row.names = FALSE)
write.csv(decisiones, "data/resumen_eda.csv", row.names = FALSE)
cat("-> Guardado: data/resumen_eda.csv\n\n")

cat("========================================\n")
cat("  EDA COMPLETADO\n")
cat("========================================\n")
cat("Archivos generados en data/:\n")
cat("  diccionario_variables.csv\n")
cat("  eda_correlaciones.csv\n")
cat("  eda_ks_tests.csv\n")
cat("  eda_outliers.csv\n")
cat("  eda_boxplots_numericas.png\n")
cat("  eda_tasas_categoricas.csv\n")
cat("  eda_colinealidad.csv\n")
cat("  eda_coldstart.csv\n")
cat("  resumen_eda.csv\n")
