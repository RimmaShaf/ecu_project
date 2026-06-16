##### Random Forest Regression ##### 
setwd("~/UNI ECU/Masters by Research/Research/Objective 2/Statistical Analysis")
library(dplyr)
library(randomForest)
library(caret)
library(e1071)

# Add Data
RFR_data <- read.csv("WF_Data_V3.csv")

##### Random Forest Prep #####
# Reprodicibility 
set.seed(444)
# Subset Data
                   #Remember to add 'RF_RBR' when sub-setting data by class#
RF_dat <- RFR_data[ , c('RBR_F1', 'TPI', 'TWI','Slope', 'Asp_C',
                        'Elev', 'YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
                        'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI', 'Soil', 'Veg_Com')] 
#precipitation left out due to no data, 
#'Soil' &'Veg_Com' removed de to low interaction and being categorical

samp <- sample(c(TRUE, FALSE), nrow(RF_dat), replace=TRUE, prob=c(0.7,0.3))
RFTrain <- subset(RF_dat, samp == TRUE)
RFTest <- subset(RF_dat, samp == FALSE)
# Standardize the Data for performance while testing
RFTrain[-3]=scale(RFTrain[-3]) 
RFTest[-3]=scale(RFTest[-3])

## Subset into variables ##
# Environment
set.seed(444)
RF_Env <- RF_dat[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C','Veg_Com',
                      'Elev', 'LG_YSLB')]
envTrain <- subset(RF_Env, samp == TRUE)
envTest <- subset(RF_Env, samp == FALSE)
# Meteorological 
set.seed(444)
RF_Met <- RF_dat[ , c('RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                      'SDI', 'DPT', 'RH', 'WBT')]
metTrain <- subset(RF_Met, samp == TRUE)
metTest <- subset(RF_Met, samp == FALSE)

##### Subset Based on Class of Burn Severity #####
## Unburnt ##
set.seed(111)
UB <- subset(RF_dat, RF_RBR == '0')
UBI <- UB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C',
               'Veg_Com','Elev', 'LG_YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
               'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')]
UBsamp <- sample(c(TRUE, FALSE), nrow(UBI), replace=TRUE, prob=c(0.7,0.3))
# Whole
UTrain <- subset(UBI, UBsamp == TRUE)
UTest <- subset(UBI, UBsamp == FALSE)
# Enviro
Uenv <- UB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C','Veg_Com',
                'Elev', 'LG_YSLB')]
Uenvtrain <- subset(Uenv, UBsamp == TRUE)
Uenvtest <- subset(Uenv, UBsamp == FALSE)
# Meteor
Umet <- UB[ , c('RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                'SDI', 'DPT', 'RH', 'WBT')]
Umettrain <- subset(Umet, UBsamp == TRUE)
Umettest <- subset(Umet, UBsamp == FALSE)
## Low Burn ##
set.seed(121)
LB <- subset(RF_dat, RF_RBR == '1')
LBI <- LB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C',
               'Veg_Com','Elev', 'LG_YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
               'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')]
LBsamp <- sample(c(TRUE, FALSE), nrow(LBI), replace=TRUE, prob=c(0.7,0.3))
# Whole
LTrain <- subset(LBI, LBsamp == TRUE)
LTest <- subset(LBI, LBsamp == FALSE)
# Enviro
Lenv <- LB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C','Veg_Com',
                'Elev', 'LG_YSLB')]
Lenvtrain <- subset(Lenv, LBsamp == TRUE)
Lenvtest <- subset(Lenv, LBsamp == FALSE)
# Meteor
Lmet <- LB[ , c('RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                'SDI', 'DPT', 'RH', 'WBT')]
Lmettrain <- subset(Lmet, LBsamp == TRUE)
Lmettest <- subset(Lmet, LBsamp == FALSE)
## Moderate Burn ##
set.seed(131)
MB <- subset(RF_dat, RF_RBR == '2')
MBI <- MB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C',
               'Veg_Com','Elev', 'LG_YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
               'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')]
MBsamp <- sample(c(TRUE, FALSE), nrow(MBI), replace=TRUE, prob=c(0.7,0.3))
# Whole
MTrain <- subset(MBI, MBsamp == TRUE)
MTest <- subset(MBI, MBsamp == FALSE)
# Enviro
Menv <- MB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C','Veg_Com',
                'Elev', 'LG_YSLB')]
Menvtrain <- subset(Menv, MBsamp == TRUE)
Menvtest <- subset(Menv, MBsamp == FALSE)
# Meteor
Mmet <- MB[ , c('RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                'SDI', 'DPT', 'RH', 'WBT')]
Mmettrain <- subset(Mmet, MBsamp == TRUE)
Mmettest <- subset(Mmet, MBsamp == FALSE)
## High ##
set.seed(141)
HB <- subset(RF_dat, RF_RBR == '3')
HBI <- HB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C',
               'Veg_Com','Elev', 'LG_YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
               'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')]
HBsamp <- sample(c(TRUE, FALSE), nrow(HBI), replace=TRUE, prob=c(0.7,0.3))
# Whole
HTrain <- subset(HBI, HBsamp == TRUE)
HTest <- subset(HBI, HBsamp == FALSE)
# Enviro
Henv <- HB[ , c('RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Aspect_C','Veg_Com',
                'Elev', 'LG_YSLB')]
Henvtrain <- subset(Henv, HBsamp == TRUE)
Henvtest <- subset(Henv, HBsamp == FALSE)
# Meteor
Hmet <- HB[ , c('RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                'SDI', 'DPT', 'RH', 'WBT')]
Hmettrain <- subset(Hmet, HBsamp == TRUE)
Hmettest <- subset(Hmet, HBsamp == FALSE)
##### Tune RF algorithm #####
trControl <- trainControl(method = "cv",
                          number = 10,
                          search = "grid") # RUN THIS BEFORE YOU START ANY OF THE COMPUTATIONS!

##### Entire data set Random Forest ##### 
# Train RF algorithm 
rf_train <- train(RBR_F1~.,
              data = RF_dat,
              metric = "RMSE",
              method = "rf",
              trControl = trControl)
print(rf_train)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
rf_mtry <- train(RBR_F1~.,
                 data = RF_dat,
                 method = "rf",
                 metric = "RMSE",
                 tuneGrid = tuneGrid,
                 trControl = trControl,
                 importance = TRUE,
                 nodesize = 14,
                 ntree = 300,
                 keep.forest = TRUE)
print(rf_mtry)
rf_mtry$bestTune$mtry
min(rf_mtry$results$RMSE) #Most Accurate mtry
Best_mtry <- rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  rf_maxnode <- train(RBR_F1~.,
                      data = RF_dat,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      maxnodes = maxnodes,
                      ntree = 300,
                      keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- rf_maxnode
}
results_mtry <- resamples(store_maxnode)
summary(results_mtry)
min(rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  rf_maxtrees <- train(RBR_F1~.,
                       data = RF_dat,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       maxnodes = 15,
                       ntree = ntree,
                       keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- rf_maxtrees
}
results_tree <- resamples(store_maxtrees)
summary(results_tree)
rf_maxtrees
# Fit the Model #
fit_rf <- randomForest(RBR_F1~.,
                       data = RF_dat,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       ntree = 2000,
                       maxnodes = 15,
                       keep.forest = TRUE)
t_rf <- train(RBR_F1~.,
                       data = RF_dat,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       ntree = 2000,
                       maxnodes = 15,
                       keep.forest = TRUE)
t_rf
densityplot(t_rf, main = 'Density results for Optimal Model')

# Use RF to Predict
prediction <- predict(fit_rf, RFTest)
confusionMatrix(prediction, RFTest$RBR_F1)
fit_rf
prediction
importance(fit_rf)
varImp(fit_rf)
varImpPlot(fit_rf, main = 'Variable Importance') 
varUsed(fit_rf, 
        by.tree=FALSE,
        count=FALSE)
partialPlot(fit_rf)
getTree(fit_rf,labelVar=TRUE)
plot(fit_rf, main = "Variable Error")

# Parsimonious Model Attempts 
RF.pm.1 <- randomForest(RBR_F1~ Slope+Asp_C+Elev+KBDI+AT+DPT+RH+WBT+SDI,
                       data = RF_dat, method = "rf", metric = "RMSE",
                       tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                       nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.1 <- train(RBR_F1~ Slope+Asp_C+Elev+KBDI+AT+DPT+RH+WBT+SDI, 
              data = RF_dat, method = "rf", metric = "RMSE",
              tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
              nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.1;RFT.pm.1
importance(RF.pm.1); varImpPlot(RF.pm.1, main = 'RF.pm.1 Variable Importance')
densityplot(RFT.pm.1, main = 'Density results for Optimal Model')

RF.pm.2 <- randomForest(RBR_F1~ Slope+Elev+DPT+RH+SDI,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.2 <- train(RBR_F1~ Slope+Elev+DPT+RH+SDI, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)

RF.pm.2;RFT.pm.2
importance(RF.pm.2); varImpPlot(RF.pm.2, main = 'RF.pm.2 Variable Importance')
densityplot(RFT.pm.2, main = 'Density results for Optimal Model')

RF.pm.3 <- randomForest(RBR_F1~ Slope+Elev+RH+SDI,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.3 <- train(RBR_F1~Slope+Elev+RH+SDI, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.3;RFT.pm.3
importance(RF.pm.3); varImpPlot(RF.pm.3, main = 'RF.pm.3 Variable Importance')
densityplot(RFT.pm.3, main = 'Density results for Optimal Model')

RF.pm.4 <- randomForest(RBR_F1~Elev+RH+SDI,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.4 <- train(RBR_F1~Elev+RH+SDI, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.4;RFT.pm.4
importance(RF.pm.4); varImpPlot(RF.pm.4, main = 'RF.pm.4 Variable Importance')
densityplot(RFT.pm.4, main = 'Density results for Optimal Model')

RF.pm.5 <- randomForest(RBR_F1~Elev+SDI,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.5 <- train(RBR_F1~Elev+SDI, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.5;RFT.pm.5
importance(RF.pm.5); varImpPlot(RF.pm.5, main = 'RF.pm.5 Variable Importance')
densityplot(RFT.pm.5, main = 'Density results for Optimal Model')

RF.pm.6 <- randomForest(RBR_F1~ Elev,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.6 <- train(RBR_F1~Elev, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.6;RFT.pm.6
importance(RF.pm.6);varImpPlot(RF.pm.6, main = 'RF.pm.6 Variable Importance')
densityplot(RFT.pm.6, main = 'Density results for Optimal Model')

RF.pm.7 <- randomForest(RBR_F1~SDI,
                        data = RF_dat, method = "rf", metric = "RMSE",
                        tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                        nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RFT.pm.7 <- train(RBR_F1~SDI, 
                  data = RF_dat, method = "rf", metric = "RMSE",
                  tuneGrid = tuneGrid, trControl = trControl, importance = TRUE,
                  nodesize = 14, ntree = 2000, maxnodes = 15, keep.forest = TRUE)
RF.pm.7;RFT.pm.7
importance(RF.pm.7);varImpPlot(RF.pm.7, main = 'RF.pm.6 Variable Importance')
densityplot(RFT.pm.7, main = 'Density results for Optimal Model')

varImpPlot(RF.pm.1, main = 'RF.pm.1 Variable Importance')
varImpPlot(RF.pm.2, main = 'RF.pm.2 Variable Importance')
varImpPlot(RF.pm.3, main = 'RF.pm.3 Variable Importance')
varImpPlot(RF.pm.4, main = 'RF.pm.4 Variable Importance')
varImpPlot(RF.pm.5, main = 'RF.pm.5 Variable Importance')
varImpPlot(RF.pm.6, main = 'RF.pm.6 Variable Importance')

##### Environmental Random Forest #####
env_rft <- train(RBR_F1~.,
                  data = RF_Env,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(env_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
env_rf_mtry <- train(RBR_F1~.,
                 data = RF_Env,
                 method = "rf",
                 metric = "RMSE",
                 tuneGrid = tuneGrid,
                 trControl = trControl,
                 importance = TRUE,
                 nodesize = 14,
                 ntree = 300,
                 keep.forest = TRUE)
print(env_rf_mtry)
env_rf_mtry$bestTune$mtry
min(env_rf_mtry$results$RMSE) #Most Accurate mtry
env_Best_mtry <- env_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = env_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  env_rf_maxnode <- train(RBR_F1~.,
                      data = RF_Env,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      maxnodes = maxnodes,
                      ntree = 300,
                      keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- env_rf_maxnode
}
env_results_mtry <- resamples(store_maxnode)
summary(env_results_mtry)
min(env_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  env_rf_maxtrees <- train(RBR_F1~.,
                       data = RF_Env,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       maxnodes = 15,
                       ntree = ntree,
                       keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- env_rf_maxtrees
}
env_results_tree <- resamples(store_maxtrees)
env_rf_maxtrees
# Fit the Model #
env_rf <- randomForest(RBR_F1~.,
                       data = RF_Env,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       ntree = 2000,
                       maxnodes = 15,
                       keep.forest = TRUE) # train or randomForest
# Use RF to Predict
envprediction <- predict(env_rf, envTest, type='response')
env_rf; tenv_rf
densityplot(tenv_rf, main = 'Environmental Density results for Optimal Model')
envprediction
importance(env_rf)
varImp(env_rf)
varImpPlot(env_rf, main = "RF Enviro Variable Importance") 
varUsed(env_rf, 
        by.tree=FALSE,
        count=FALSE)
partialPlot(env_rf)
getTree(env_rf,labelVar=TRUE)
plot(env_rf, main = "RF Enviro Error")

##### Meteorological Random Forest #####
met_rft <- train(RBR_F1~.,
                 data = RF_Met,
                 metric = "RMSE",
                 method = "rf",
                 trControl = trControl)
print(met_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
met_rf_mtry <- train(RBR_F1~.,
                     data = RF_Met,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 300,
                     keep.forest = TRUE)
print(met_rf_mtry)
met_rf_mtry$bestTune$mtry
min(met_rf_mtry$results$RMSE) #Most Accurate mtry
met_Best_mtry <- met_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = met_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  met_rf_maxnode <- train(RBR_F1~.,
                          data = RF_Met,
                          method = "rf",
                          metric = "RMSE",
                          tuneGrid = tuneGrid,
                          trControl = trControl,
                          importance = TRUE,
                          nodesize = 14,
                          maxnodes = maxnodes,
                          ntree = 300,
                          keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- met_rf_maxnode
}
met_results_mtry <- resamples(store_maxnode)
summary(met_results_mtry)
min(met_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  met_rf_maxtrees <- train(RBR_F1~.,
                           data = RF_Met,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = 15,
                           ntree = ntree,
                           keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- met_rf_maxtrees
}
met_results_tree <- resamples(store_maxtrees)
met_rf_maxtrees
# Fit the Model #
met_rf <- randomForest(RBR_F1~.,
                       data = RF_Met,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       ntree = 2000,
                       maxnodes = 15,
                       keep.forest = TRUE) # train or randomForest
# Use RF to Predict
metprediction <- predict(met_rf, metTest)
met_rf; tmet_rf
densityplot(tmet_rf, main = 'Meteorological Density results for Optimal Model')
metprediction
importance(met_rf)
varImp(met_rf)
varImpPlot(met_rf, main = "RF Meteor Variable Importance") 
varUsed(met_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(met_rf,labelVar=TRUE)
plot(met_rf, main = "RF Meteor Error")

##### Unburnt RF #####
U_rft <- train(RBR_F1~.,
                 data = UTrain,
                 metric = "RMSE",
                 method = "rf",
                 trControl = trControl)
print(U_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
U_rf_mtry <- train(RBR_F1~.,
                     data = UTrain,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 300,
                     keep.forest = TRUE)
print(U_rf_mtry)
U_rf_mtry$bestTune$mtry
min(U_rf_mtry$results$RMSE) #Most Accurate mtry
U_Best_mtry <- U_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = U_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  U_rf_maxnode <- train(RBR_F1~.,
                          data = UTrain,
                          method = "rf",
                          metric = "RMSE",
                          tuneGrid = tuneGrid,
                          trControl = trControl,
                          importance = TRUE,
                          nodesize = 14,
                          maxnodes = maxnodes,
                          ntree = 300,
                          keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- U_rf_maxnode
}
U_results_mtry <- resamples(store_maxnode)
summary(U_results_mtry)
min(U_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  U_rf_maxtrees <- train(RBR_F1~.,
                           data = UTrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = 15,
                           ntree = ntree,
                           keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- U_rf_maxtrees
}
U_results_tree <- resamples(store_maxtrees)
summary(U_results_tree)
U_rf_maxtrees
# Fit the Model #
U_rf <- randomForest(RBR_F1~.,
                       UTrain,
                       method = "rf",
                       metric = "RMSE",
                       tuneGrid = tuneGrid,
                       trControl = trControl,
                       importance = TRUE,
                       nodesize = 14,
                       ntree = 2000,
                       maxnodes = 15,
                       keep.forest = TRUE)
# Use RF to Predict
U_prediction <- predict(U_rf, UTest)
U_rf
U_prediction
importance(U_rf)
varImp(U_rf)
varImpPlot(U_rf, main = 'Unburnt RF Variable Importance')
varUsed(U_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(U_rf,labelVar=TRUE)
plot(U_rf, main = "RF Error")

##### Unburnt Enviro RF #####
Uenv_rft <- train(RBR_F1~.,
               data = Uenvtrain,
               metric = "RMSE",
               method = "rf",
               trControl = trControl)
print(Uenv_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Uenv_rf_mtry <- train(RBR_F1~.,
                   data = Uenvtrain,
                   method = "rf",
                   metric = "RMSE",
                   tuneGrid = tuneGrid,
                   trControl = trControl,
                   importance = TRUE,
                   nodesize = 14,
                   ntree = 300,
                   keep.forest = TRUE)
print(Uenv_rf_mtry)
Uenv_rf_mtry$bestTune$mtry
min(Uenv_rf_mtry$results$RMSE) #Most Accurate mtry
Uenv_Best_mtry <- Uenv_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Uenv_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Uenv_rf_maxnode <- train(RBR_F1~.,
                        data = Uenvtrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        maxnodes = maxnodes,
                        ntree = 300,
                        keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Uenv_rf_maxnode
}
Uenv_results_mtry <- resamples(store_maxnode)
summary(Uenv_results_mtry)
min(Uenv_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Uenv_rf_maxtrees <- train(RBR_F1~.,
                         data = Uenvtrain,
                         method = "rf",
                         metric = "RMSE",
                         tuneGrid = tuneGrid,
                         trControl = trControl,
                         importance = TRUE,
                         nodesize = 14,
                         maxnodes = 15,
                         ntree = ntree,
                         keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Uenv_rf_maxtrees
}
Uenv_results_tree <- resamples(store_maxtrees)
summary(Uenv_results_tree)
Uenv_rf_maxtrees
# Fit the Model #
Uenv_rf <- randomForest(RBR_F1~.,
                     Uenvtrain,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 2000,
                     maxnodes = 15,
                     keep.forest = TRUE)
# Use RF to Predict
Uenv_prediction <- predict(Uenv_rf, Uenvtest)
Uenv_rf
Uenv_prediction
importance(Uenv_rf)
varImp(Uenv_rf)
varImpPlot(Uenv_rf, main = 'Unburnt RF Enviro Variable Importance')
varUsed(Uenv_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Uenv_rf,labelVar=TRUE)
plot(Uenv_rf, main = "Unburnt RF Enviro Error")

##### Unburnt Meteor RF ##### 
Umet_rft <- train(RBR_F1~.,
                  data = Umettrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Umet_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Umet_rf_mtry <- train(RBR_F1~.,
                      data = Umettrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Umet_rf_mtry)
Umet_rf_mtry$bestTune$mtry
min(Umet_rf_mtry$results$RMSE) #Most Accurate mtry
Umet_Best_mtry <- Umet_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Umet_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Umet_rf_maxnode <- train(RBR_F1~.,
                           data = Umettrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Umet_rf_maxnode
}
Umet_results_mtry <- resamples(store_maxnode)
summary(Umet_results_mtry)
min(Umet_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Umet_rf_maxtrees <- train(RBR_F1~.,
                            data = Umettrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Umet_rf_maxtrees
}
Umet_results_tree <- resamples(store_maxtrees)
Umet_rf_maxtrees
# Fit the Model #
Umet_rf <- randomForest(RBR_F1~.,
                        Umettrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Umet_prediction <- predict(Umet_rf, Umettest)
Umet_rf
Umet_prediction
importance(Umet_rf)
varImp(Umet_rf)
varImpPlot(Umet_rf, main = 'Unburnt RF Meteor Variable Importance')
varUsed(Umet_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Umet_rf,labelVar=TRUE)
plot(Umet_rf, main = "Unburnt RF Meteor Error")

##### Low RF #####
L_rft <- train(RBR_F1~.,
               data = LTrain,
               metric = "RMSE",
               method = "rf",
               trControl = trControl)
print(L_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
L_rf_mtry <- train(RBR_F1~.,
                   data = LTrain,
                   method = "rf",
                   metric = "RMSE",
                   tuneGrid = tuneGrid,
                   trControl = trControl,
                   importance = TRUE,
                   nodesize = 14,
                   ntree = 300,
                   keep.forest = TRUE)
print(L_rf_mtry)
L_rf_mtry$bestTune$mtry
min(U_rf_mtry$results$RMSE) #Most Accurate mtry
L_Best_mtry <- L_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = L_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  L_rf_maxnode <- train(RBR_F1~.,
                        data = LTrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        maxnodes = maxnodes,
                        ntree = 300,
                        keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- L_rf_maxnode
}
L_results_mtry <- resamples(store_maxnode)
summary(L_results_mtry)
min(L_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  L_rf_maxtrees <- train(RBR_F1~.,
                         data = LTrain,
                         method = "rf",
                         metric = "RMSE",
                         tuneGrid = tuneGrid,
                         trControl = trControl,
                         importance = TRUE,
                         nodesize = 14,
                         maxnodes = 15,
                         ntree = ntree,
                         keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- L_rf_maxtrees
}
L_results_tree <- resamples(store_maxtrees)
summary(L_results_tree)
L_rf_maxtrees
# Fit the Model #
L_rf <- randomForest(RBR_F1~.,
                     LTrain,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 2000,
                     maxnodes = 15,
                     keep.forest = TRUE)
# Use RF to Predict
L_prediction <- predict(L_rf, LTest)
L_rf
L_prediction
importance(L_rf)
varImp(L_rf)
varImpPlot(L_rf, main = 'Low burn RF Variable Importance')
varUsed(L_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(L_rf,labelVar=TRUE)
plot(L_rf, main = "Low Burn RF Error")

##### Low Burn Enviro RF #####
Lenv_rft <- train(RBR_F1~.,
                  data = Lenvtrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Lenv_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Lenv_rf_mtry <- train(RBR_F1~.,
                      data = Lenvtrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Lenv_rf_mtry)
Lenv_rf_mtry$bestTune$mtry
min(Lenv_rf_mtry$results$RMSE) #Most Accurate mtry
Lenv_Best_mtry <- Lenv_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Lenv_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Lenv_rf_maxnode <- train(RBR_F1~.,
                           data = Lenvtrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Lenv_rf_maxnode
}
Lenv_results_mtry <- resamples(store_maxnode)
summary(Lenv_results_mtry)
min(Lenv_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Lenv_rf_maxtrees <- train(RBR_F1~.,
                            data = Lenvtrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Lenv_rf_maxtrees
}
Lenv_results_tree <- resamples(store_maxtrees)
summary(Lenv_results_tree)
Lenv_rf_maxtrees
# Fit the Model #
Lenv_rf <- randomForest(RBR_F1~.,
                        Lenvtrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Lenv_prediction <- predict(Lenv_rf, Lenvtest)
Lenv_rf
Lenv_prediction
importance(Lenv_rf)
varImp(Lenv_rf)
varImpPlot(Lenv_rf, main = 'Low burn RF Enviro Variable Importance')
varUsed(Lenv_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Lenv_rf,labelVar=TRUE)
plot(Lenv_rf, main = "Low burn RF Enviro Error")

##### Low Burn Meteor RF ##### 
Lmet_rft <- train(RBR_F1~.,
                  data = Lmettrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Lmet_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Lmet_rf_mtry <- train(RBR_F1~.,
                      data = Lmettrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Lmet_rf_mtry)
Lmet_rf_mtry$bestTune$mtry
min(Lmet_rf_mtry$results$RMSE) #Most Accurate mtry
Lmet_Best_mtry <- Lmet_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Lmet_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Lmet_rf_maxnode <- train(RBR_F1~.,
                           data = Lmettrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Lmet_rf_maxnode
}
Lmet_results_mtry <- resamples(store_maxnode)
min(Lmet_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Lmet_rf_maxtrees <- train(RBR_F1~.,
                            data = Lmettrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Lmet_rf_maxtrees
}
Lmet_results_tree <- resamples(store_maxtrees)
Lmet_rf_maxtrees
# Fit the Model #
Lmet_rf <- randomForest(RBR_F1~.,
                        Lmettrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Lmet_prediction <- predict(Lmet_rf, Lmettest)
Lmet_rf
Lmet_prediction
importance(Lmet_rf)
varImp(Lmet_rf)
varImpPlot(Lmet_rf, main = 'Low Burn RF Meteor Variable Importance')
varUsed(Lmet_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Lmet_rf,labelVar=TRUE)
plot(Lmet_rf, main = "Low burn RF Meteor Error")

##### Moderate RF ####
M_rft <- train(RBR_F1~.,
               data = MTrain,
               metric = "RMSE",
               method = "rf",
               trControl = trControl)
print(M_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
M_rf_mtry <- train(RBR_F1~.,
                   data = MTrain,
                   method = "rf",
                   metric = "RMSE",
                   tuneGrid = tuneGrid,
                   trControl = trControl,
                   importance = TRUE,
                   nodesize = 14,
                   ntree = 300,
                   keep.forest = TRUE)
print(M_rf_mtry)
M_rf_mtry$bestTune$mtry
min(M_rf_mtry$results$RMSE) #Most Accurate mtry
M_Best_mtry <- M_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = M_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  M_rf_maxnode <- train(RBR_F1~.,
                        data = MTrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        maxnodes = maxnodes,
                        ntree = 300,
                        keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- M_rf_maxnode
}
M_results_mtry <- resamples(store_maxnode)
min(M_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  M_rf_maxtrees <- train(RBR_F1~.,
                         data = MTrain,
                         method = "rf",
                         metric = "RMSE",
                         tuneGrid = tuneGrid,
                         trControl = trControl,
                         importance = TRUE,
                         nodesize = 14,
                         maxnodes = 15,
                         ntree = ntree,
                         keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- M_rf_maxtrees
}
M_results_tree <- resamples(store_maxtrees)
M_rf_maxtrees
# Fit the Model #
M_rf <- randomForest(RBR_F1~.,
                     MTrain,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 2000,
                     maxnodes = 15,
                     keep.forest = TRUE)
# Use RF to Predict
M_prediction <- predict(M_rf, MTest)
M_rf
M_prediction
importance(M_rf)
varImp(M_rf)
varImpPlot(M_rf, main = 'Moderate burn RF Variable Importance')
varUsed(M_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(M_rf,labelVar=TRUE)
plot(M_rf, main = "Moderate Burn RF Error")

##### Moderate Burn Enviro RF #####
Menv_rft <- train(RBR_F1~.,
                  data = Menvtrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Menv_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Menv_rf_mtry <- train(RBR_F1~.,
                      data = Menvtrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Menv_rf_mtry)
Menv_rf_mtry$bestTune$mtry
max(Menv_rf_mtry$results$RMSE) #Most Accurate mtry
Menv_Best_mtry <- Menv_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Menv_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Menv_rf_maxnode <- train(RBR_F1~.,
                           data = Menvtrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Menv_rf_maxnode
}
Menv_results_mtry <- resamples(store_maxnode)
summary(Menv_results_mtry)
min(Menv_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Menv_rf_maxtrees <- train(RBR_F1~.,
                            data = Menvtrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Menv_rf_maxtrees
}
Menv_results_tree <- resamples(store_maxtrees)
Menv_rf_maxtrees
# Fit the Model #
Menv_rf <- randomForest(RBR_F1~.,
                        Menvtrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Menv_prediction <- predict(Menv_rf, Menvtest)
Menv_rf
Menv_prediction
importance(Menv_rf)
varImp(Menv_rf)
varImpPlot(Menv_rf, main = 'Moderate burn RF Enviro Variable Importance')
varUsed(Menv_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Menv_rf,labelVar=TRUE)
plot(Menv_rf, main = "Moderate burn RF Enviro Error")

##### Moderate Burn Meteor RF ##### 
Mmet_rft <- train(RBR_F1~.,
                  data = Mmettrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Mmet_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Mmet_rf_mtry <- train(RBR_F1~.,
                      data = Mmettrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Mmet_rf_mtry)
Mmet_rf_mtry$bestTune$mtry
min(Mmet_rf_mtry$results$RMSE) #Most Accurate mtry
Mmet_Best_mtry <- Mmet_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Mmet_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Mmet_rf_maxnode <- train(RBR_F1~.,
                           data = Mmettrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Mmet_rf_maxnode
}
Mmet_results_mtry <- resamples(store_maxnode)
min(Mmet_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Mmet_rf_maxtrees <- train(RBR_F1~.,
                            data = Mmettrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Mmet_rf_maxtrees
}
Mmet_results_tree <- resamples(store_maxtrees)
Mmet_rf_maxtrees
# Fit the Model #
Mmet_rf <- randomForest(RBR_F1~.,
                        Mmettrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Mmet_prediction <- predict(Mmet_rf, Mmettest)
Mmet_rf
Mmet_prediction
importance(Mmet_rf)
varImp(Mmet_rf)
varImpPlot(Mmet_rf, main = 'Moderate Burn RF Meteor Variable Importance')
varUsed(Mmet_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Mmet_rf,labelVar=TRUE)
plot(Mmet_rf, main = "Moderate burn RF Meteor Error")

##### High RF #####
H_rft <- train(RBR_F1~.,
               data = HTrain,
               metric = "RMSE",
               method = "rf",
               trControl = trControl)
print(H_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
H_rf_mtry <- train(RBR_F1~.,
                   data = HTrain,
                   method = "rf",
                   metric = "RMSE",
                   tuneGrid = tuneGrid,
                   trControl = trControl,
                   importance = TRUE,
                   nodesize = 14,
                   ntree = 300,
                   keep.forest = TRUE)
print(H_rf_mtry)
H_rf_mtry$bestTune$mtry
min(H_rf_mtry$results$RMSE) #Most Accurate mtry
H_Best_mtry <- H_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = H_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  H_rf_maxnode <- train(RBR_F1~.,
                        data = HTrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        maxnodes = maxnodes,
                        ntree = 300,
                        keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- H_rf_maxnode
}
H_results_mtry <- resamples(store_maxnode)
min(H_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  H_rf_maxtrees <- train(RBR_F1~.,
                         data = HTrain,
                         method = "rf",
                         metric = "RMSE",
                         tuneGrid = tuneGrid,
                         trControl = trControl,
                         importance = TRUE,
                         nodesize = 14,
                         maxnodes = 15,
                         ntree = ntree,
                         keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- H_rf_maxtrees
}
H_results_tree <- resamples(store_maxtrees)
H_rf_maxtrees
# Fit the Model #
H_rf <- randomForest(RBR_F1~.,
                     HTrain,
                     method = "rf",
                     metric = "RMSE",
                     tuneGrid = tuneGrid,
                     trControl = trControl,
                     importance = TRUE,
                     nodesize = 14,
                     ntree = 2000,
                     maxnodes = 15,
                     keep.forest = TRUE)
# Use RF to Predict
H_prediction <- predict(H_rf, HTest)
H_rf
H_prediction
importance(H_rf)
varImp(H_rf)
varImpPlot(H_rf, main = 'High burn RF Variable Importance')
varUsed(H_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(H_rf,labelVar=TRUE)
plot(H_rf, main = "High Burn RF Error")

##### High Burn Enviro RF #####
Henv_rft <- train(RBR_F1~.,
                  data = Henvtrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Henv_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Henv_rf_mtry <- train(RBR_F1~.,
                      data = Henvtrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Henv_rf_mtry)
Henv_rf_mtry$bestTune$mtry
min(Henv_rf_mtry$results$RMSE) #Most Accurate mtry
Henv_Best_mtry <- Henv_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Henv_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Henv_rf_maxnode <- train(RBR_F1~.,
                           data = Henvtrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Henv_rf_maxnode
}
Henv_results_mtry <- resamples(store_maxnode)
min(Henv_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Henv_rf_maxtrees <- train(RBR_F1~.,
                            data = Henvtrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Henv_rf_maxtrees
}
Henv_results_tree <- resamples(store_maxtrees)
Henv_rf_maxtrees
# Fit the Model #
Henv_rf <- randomForest(RBR_F1~.,
                        Henvtrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Henv_prediction <- predict(Henv_rf, Henvtest)
Henv_rf
Henv_prediction
importance(Henv_rf)
varImp(Henv_rf)
varImpPlot(Henv_rf, main = 'High burn RF Enviro Variable Importance')
varUsed(Henv_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Henv_rf,labelVar=TRUE)
plot(Henv_rf, main = "High burn RF Enviro Error")

##### High Burn Meteor RF ##### 
Hmet_rft <- train(RBR_F1~.,
                  data = Hmettrain,
                  metric = "RMSE",
                  method = "rf",
                  trControl = trControl)
print(Hmet_rft)
# Tune the Model to determine best mtry
set.seed(1234)
tuneGrid <- expand.grid(.mtry = c(1: 10)) # Construct a vector with a value of 1 to 10 
Hmet_rf_mtry <- train(RBR_F1~.,
                      data = Hmettrain,
                      method = "rf",
                      metric = "RMSE",
                      tuneGrid = tuneGrid,
                      trControl = trControl,
                      importance = TRUE,
                      nodesize = 14,
                      ntree = 300,
                      keep.forest = TRUE)
print(Hmet_rf_mtry)
Hmet_rf_mtry$bestTune$mtry
min(Hmet_rf_mtry$results$RMSE) #Most Accurate mtry
Hmet_Best_mtry <- Hmet_rf_mtry$bestTune$mtry
# Search Best Maxnodes 
store_maxnode <- list()
tuneGrid <- expand.grid(.mtry = Hmet_Best_mtry)
for (maxnodes in c(5: 15)) {
  set.seed(1234)
  Hmet_rf_maxnode <- train(RBR_F1~.,
                           data = Hmettrain,
                           method = "rf",
                           metric = "RMSE",
                           tuneGrid = tuneGrid,
                           trControl = trControl,
                           importance = TRUE,
                           nodesize = 14,
                           maxnodes = maxnodes,
                           ntree = 300,
                           keep.forest = TRUE)
  current_iteration <- toString(maxnodes)
  store_maxnode[[current_iteration]] <- Hmet_rf_maxnode
}
Hmet_results_mtry <- resamples(store_maxnode)
min(Hmet_rf_maxnode$results$RMSE)
# Search best No. Trees
store_maxtrees <- list()
for (ntree in c(250, 300, 350, 400, 450, 500, 550, 600, 800, 1000, 2000)) {
  set.seed(5678)
  Hmet_rf_maxtrees <- train(RBR_F1~.,
                            data = Hmettrain,
                            method = "rf",
                            metric = "RMSE",
                            tuneGrid = tuneGrid,
                            trControl = trControl,
                            importance = TRUE,
                            nodesize = 14,
                            maxnodes = 15,
                            ntree = ntree,
                            keep.forest = TRUE)
  key <- toString(ntree)
  store_maxtrees[[key]] <- Hmet_rf_maxtrees
}
Hmet_results_tree <- resamples(store_maxtrees)
Hmet_rf_maxtrees
# Fit the Model #
Hmet_rf <- randomForest(RBR_F1~.,
                        Hmettrain,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        keep.forest = TRUE)
# Use RF to Predict
Hmet_prediction <- predict(Hmet_rf, Hmettest)
Hmet_rf$proximity
Hmet_prediction
confusionMatrix(Hmet_prediction)
importance(Hmet_rf, scale = FALSE)
varImp(Hmet_rf)
varImpPlot(Hmet_rf, main = 'High Burn RF Meteor Variable Importance')
varUsed(Hmet_rf, 
        by.tree=FALSE,
        count=FALSE)
getTree(Hmet_rf,labelVar=TRUE)
plot(Hmet_rf, main = "High burn RF Meteor Error")
treesize(Hmet_rf, terminal=TRUE)


Test_Hmet_rf <- randomForest(RBR_F1~.,
                        Hmettest,
                        method = "rf",
                        metric = "RMSE",
                        tuneGrid = tuneGrid,
                        trControl = trControl,
                        importance = TRUE,
                        nodesize = 14,
                        ntree = 2000,
                        maxnodes = 15,
                        proximity = TRUE,
                        keep.forest = TRUE)
Test_Hmet_rf
importance(Test_Hmet_rf) #scale = FALSE)
rmse <- sqrt(mean((Hmettest$RBR_F1 - Hmet_prediction)^2))
rmse
cat("Testing RMSE: ", rmse, "\n")
