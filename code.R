#  1. Load Libraries
install.packages("tidyverse")
install.packages("caret")
install.packages("randomForest")
install.packages("xgboost")
install.packages("pROC")
install.packages("e1071")

library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(pROC)
library(e1071)

#  2. Load Dataset

df <- read.csv("/content/diabetes.csv")  # Ensure diabetes.csv is uploaded
str(df)
summary(df)

#  3. Data Cleaning & Preprocessing
# Replace 0s with NA for specific columns
cols_with_zeros <- c("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
df[cols_with_zeros] <- lapply(df[cols_with_zeros], function(x) ifelse(x == 0, NA, x))

# Impute missing values using median
df[cols_with_zeros] <- lapply(df[cols_with_zeros], function(x) ifelse(is.na(x), median(x, na.rm = TRUE), x))

#  4. Train-Test Split (80:20)
set.seed(42)
index <- createDataPartition(df$Outcome, p = 0.8, list = FALSE)
train <- df[index, ]
test <- df[-index, ]

#  5. Logistic Regression
log_model <- glm(Outcome ~ ., data = train, family = binomial)
log_probs <- predict(log_model, test, type = "response")
log_preds <- ifelse(log_probs > 0.5, 1, 0)

cat("\n Logistic Regression Confusion Matrix:\n")
print(confusionMatrix(as.factor(log_preds), as.factor(test$Outcome)))

#  6. Random Forest
rf_model <- randomForest(as.factor(Outcome) ~ ., data = train, ntree = 100, importance = TRUE)
rf_preds <- predict(rf_model, test)

cat("\n Random Forest Confusion Matrix:\n")
print(confusionMatrix(rf_preds, as.factor(test$Outcome)))

#  Feature Importance Plot (Random Forest)
varImpPlot(rf_model)

#  7. XGBoost
# Convert to matrix format
train_matrix <- xgb.DMatrix(data = as.matrix(train[, -9]), label = train$Outcome)
test_matrix <- xgb.DMatrix(data = as.matrix(test[, -9]), label = test$Outcome)

xgb_model <- xgboost(data = train_matrix, label = train$Outcome,
                     max.depth = 4, eta = 0.1, nround = 100,
                     objective = "binary:logistic", verbose = 0)

xgb_probs <- predict(xgb_model, test_matrix)
xgb_preds <- ifelse(xgb_probs > 0.5, 1, 0)

cat("\n XGBoost Confusion Matrix:\n")
print(confusionMatrix(as.factor(xgb_preds), as.factor(test$Outcome)))

#  Feature Importance Plot (XGBoost)
importance <- xgb.importance(model = xgb_model)
xgb.plot.importance(importance_matrix = importance)

#  8. ROC Curve Comparison
log_roc <- roc(test$Outcome, log_probs)
rf_roc <- roc(test$Outcome, as.numeric(predict(rf_model, test, type = "prob")[,2]))
xgb_roc <- roc(test$Outcome, xgb_probs)

# Plot all ROC curves
plot(log_roc, col = "blue", print.auc = TRUE, main = "ROC Curve Comparison")
plot(rf_roc, col = "green", add = TRUE, print.auc = TRUE)
plot(xgb_roc, col = "red", add = TRUE, print.auc = TRUE)
legend("bottomright", legend = c("Logistic", "Random Forest", "XGBoost"),
       col = c("blue", "green", "red"), lwd = 2)

