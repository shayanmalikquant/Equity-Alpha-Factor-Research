library(tidyverse)
library(dplyr)
library(zoo)
library(ggplot2)
library(corrplot)
getwd()
setwd("/Users/shayanmalik/Documents/R_pathway")
sp500 <- read.csv("sp500.csv")
str(sp500) #used to check the data structure
summary(sp500) #used to summarize the data
head(sp500) #used to view the first 6 rows of our dataset 
sp500$date <- as.Date(sp500$date)
sp500 <- sp500[order(sp500$date), ]
colSums(is.na(sp500)) #used to check for any missing values
sp500 <- na.omit(sp500) #used to omit any missing values
install.packages("quantmod")
library(quantmod)
sp500$logreturn <- log(sp500$close / lag(sp500$close)) #computing log returns for to utilize when calculating volatility, momentum etc.
sp500$return <- ((sp500$close - lag(sp500$close)) / lag(sp500$close)) #this is our target variable; the simple return 
sp500$momentum <- (sp500$close / lag(sp500$close, 5)) - 1
sp500$volatility <- rollapply(sp500$logreturn, width = 5, FUN = sd, fill = NA, align = "right")
sp500$volumeratio <- sp500$volume / rollapply(sp500$volume, width = 5, FUN = mean, fill = NA, align = "right")
sp500$ma10ratio <- sp500$close / rollapply(sp500$close, width = 10, FUN = mean, fill = NA, align = "right")
sp500$rsi <- RSI(sp500$close, n = 14)
sp500$lagreturn <- lag(sp500$return, 1)
sp500 <- sp500 |>
  drop_na(return,momentum, volatility, volumeratio, ma10ratio, rsi, lagreturn)
predictor_vars <- c("return","momentum", "volatility", "volumeratio", "ma10ratio", "rsi", "lagreturn")
scaled_predictors <- scale(sp500[, predictor_vars])
sp500modeldata <- data.frame(
  date = sp500$date,
  return = sp500$return,
  scaled_predictors
)
write.csv(sp500modeldata, "cleaned_sp500_model_data.csv", row.names = FALSE)
ggplot(sp500modeldata, aes(x = date, y = return)) +
  geom_line(color = "steelblue") +
  labs(title = "Time Series of Daily Returns",
       x = "Date", y = "Return")
cor_predictors <- data.frame(
  Return      = sp500modeldata$return,
  Momentum    = sp500modeldata$momentum,
  Volatility  = sp500modeldata$volatility,
  VolumeRatio = sp500modeldata$volumeratio,
  MA10_Ratio  = sp500modeldata$ma10ratio,
  RSI         = sp500modeldata$rsi,
  LagReturn   = sp500modeldata$lagreturn
)
cor_predictors <- na.omit(cor_predictors)
cor_predictors <- as.data.frame(lapply(cor_predictors, as.numeric))
corr_matrix <- cor(cor_predictors, use = "pairwise.complete.obs")
corrplot(corr_matrix, method = "color", type = "upper", tl.col = "black", tl.cex = 0.8)
ggplot(sp500modeldata, aes(x = return)) +
  geom_histogram(bins = 50, fill = "skyblue", color = "white") +
  labs(title = "Histogram of Daily Returns",
       x = "Daily Return", y = "Frequency")
factor_names <- names(scaled_predictors)
for (f in factor_names) {
  p <- ggplot(sp500modeldata, aes_string(x = f, y = "return")) +
    geom_point(alpha = 0.2, color = "darkgray") +
    geom_smooth(method = "lm", color = "blue") +
    labs(title = paste("Scatterplot:", f, "vs Return"))
  
  print(p)
}
ggplot(sp500modeldata, aes(y = return)) +
  geom_boxplot(fill = "orange") +
  labs(title = "Return Outliers (Boxplot)", y = "Return")
#step4
library(caret)
set.seed(123)
train_index <- sample(1:nrow(sp500modeldata),size = 0.8*nrow(sp500modeldata))
train_data<- sp500modeldata[train_index,]
test_data<- sp500modeldata[-train_index,]
test_data<- na.omit(test_data)
OLS_model <- lm(return~momentum+volatility+volumeratio+ma10ratio+rsi+lagreturn,data = train_data)
summary(OLS_model)
OLS_pred <- predict(OLS_model,newdata = test_data)
rmse <- sqrt(mean((OLS_pred-test_data$return)^2))
print(rmse)
par(mfrow = c(2,2))
plot(OLS_pred)
par(mfrow = c(1,1))
#step5
install.packages("glmnet")
library(glmnet)
x_train <- as.matrix(train_data[,c("momentum", "volatility", "volumeratio", "ma10ratio", "rsi", "lagreturn")])
y_train <- train_data$return
x_test <- as.matrix(test_data[,c("momentum", "volatility", "volumeratio", "ma10ratio", "rsi", "lagreturn")])
cv_ridge <- cv.glmnet(x_train,y_train,alpha=0)
ridge_pred <- predict(cv_ridge, s = "lambda.min", newx = x_test)
ridge_rmse <- sqrt(mean((test_data$return - ridge_pred)^2))
cv_lasso <- cv.glmnet(x_train, y_train, alpha = 1)
lasso_pred <- predict(cv_lasso, s = "lambda.min", newx = x_test)
lasso_rmse <- sqrt(mean((test_data$return - lasso_pred)^2))
print(ridge_rmse)
print(lasso_rmse)
coef(cv_ridge)
coef(cv_lasso)
r2_ridge <- 1 - sum((test_data$return - ridge_pred)^2) / sum((test_data$return - mean(test_data$return))^2)
r2_lasso <- 1 - sum((test_data$return - lasso_pred)^2) / sum((test_data$return - mean(test_data$return))^2)
print(c(ridge_rmse = ridge_rmse, r2_ridge = r2_ridge))
print(c(lasso_rmse = lasso_rmse, r2_lasso = r2_lasso))
#step6
train_data$direction <- ifelse(train_data$return > 0, 1, 0)
test_data$direction  <- ifelse(test_data$return  > 0, 1, 0)
logit <- glm(direction ~ momentum + volatility + volumeratio + ma10ratio + rsi + lagreturn,
             data = train_data, family = binomial)
prob <- predict(logit, newdata = test_data, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
accuracy <- mean(pred_class == test_data$direction)
print(accuracy)
table(Predicted = pred_class, Actual = test_data$direction)
#step7
pca_input <- train_data[, c("momentum","volatility","volumeratio","ma10ratio","rsi","lagreturn")]
pca <- prcomp(pca_input, scale. = TRUE)
summary(pca)
biplot(pca)
pca_test_scores <- predict(pca, newdata = test_data[,c("momentum","volatility","volumeratio","ma10ratio","rsi","lagreturn")])
pca_model <- lm(train_data$return ~ ., data = as.data.frame(pca$x))
pca_test_scores <- as.data.frame(predict(pca, newdata = test_data[, c("momentum","volatility","volumeratio","ma10ratio","rsi","lagreturn")]))
pca_pred <- predict(pca_model, newdata = pca_test_scores)
pca_rmse <- sqrt(mean((test_data$return - pca_pred)^2))
sst <- sum((test_data$return - mean(test_data$return))^2)
sse <- sum((test_data$return - pca_pred)^2)
pca_r2 <- 1 - sse/sst
print(pca_rmse)
print(pca_r2)
#step8
set.seed(123)
kmeans_result <- kmeans(pca_input, centers = 3, nstart = 20)
train_data$cluster <- kmeans_result$cluster
plot(train_data$momentum, train_data$volatility, 
     col = train_data$cluster, pch = 19,
     main = "K-Means Clusters (k=3)", xlab = "Momentum", ylab = "Volatility")
#Performance Metrics
library(tibble)
library(dplyr)
library(ggplot2)
pred_list <- list(
  OLS   = OLS_pred,
  Ridge = as.numeric(ridge_pred),
  LASSO = as.numeric(lasso_pred),
  PCA   = pca_pred
)
compute_simple_metrics <- function(y_true, y_pred) {
  signal <- ifelse(y_pred > 0, 1, -1)
  strategy_ret <- y_true * signal
  hit_rate <- mean(sign(y_true) == signal)
  sharpe <- mean(strategy_ret) / sd(strategy_ret) * sqrt(252)
  c(HitRate = round(hit_rate, 4), Sharpe_Ann = round(sharpe, 4))
}
summary_tbl <- tibble(
  Model = names(pred_list),
  t(sapply(pred_list, function(pred) compute_simple_metrics(test_data$return, pred)))
)
print(summary_tbl)

