##### Regression Models for the WF #####
setwd("~/UNI ECU/Masters by Research/Research/Objective 2/Statistical Analysis")

# General Packages 
library(devtools)
library(moments)
library(lattice)
library(tidyverse)
library(car)

##### Data Prep #####
# Data
WF_data <- read.csv("WF_Data_V3.csv", header=TRUE)
# Subset Data
All <- WF_data[ , c('LWBS', 'FP_TSI', 'ACQ_Tim', 'RF_RBR', 'RF_RBRcat','RBR_F1','TPI', 'TWI','Soil','Slope', 'Asp_C',
                    'Veg_Com','Elev', 'YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
                    'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')] #Precipitation Removed due to no data (0) 
Env <- WF_data[ , c('LWBS', 'FP_TSI', 'ACQ_Tim', 'RF_RBR','RBR_F1', 'TPI', 'TWI','Soil','Slope', 'Asp_C','Veg_Com',
                    'Elev', 'YSLB')]
Met <- WF_data[ , c('LWBS', 'FP_TSI', 'ACQ_Tim','RF_RBR','RBR_F1', 'WS', 'WSA', 'WDC', 'WDAC', 'AT', 'KBDI', 
                    'SDI', 'DPT', 'RH', 'WBT')] #Precipitation Removed due to no data (0)

##### ANOVA for Veg_Com and Soil ##### 
ano.1 <- aov(Veg_Com ~ RBR_F1, data = All); summary(ano.1)
ano.2 <- aov(Soil~ RBR_F1, data = All); summary(ano.2)
ano.3 <- aov(RF_RBR ~ Soil + Veg_Com, data = All); summary(ano.3)
ano.4 <- aov(Veg_Com ~ Soil, data = All); summary(ano.4)
ano.5 <- aov(RBR_F1 ~ Veg_Com + Soil + Slope, data = All); summary(ano.5)

par(mfrow=c(2,2))
plot(ano.3)

##### Scatter plot ##### 
scatterplot(SDI~RBR_F1, data=All,
            boxplots=FALSE,
            regLine= list(col= 'Red', lwd = 3),
            legend = TRUE,
            xlab = 'RBR_F1',
            ylab = 'Soil Dryness Index',
            smooth = FALSE,
            ellipse = FALSE,
            col = 'Blue',
            pch = 19)
# Histogram
hist(All$ACQ_Tim)
abline(v = mean(All$WSA), col='red', lwd = 3)
lines(density(All$Elev), col = 'green', lwd = 3)

##### Linear regression Model ######
library(heplots)
library(rgl)

ALL.lm <- lm(cbind(RBR_F1, TPI, TWI, Soil, Slope, Aspect_C, Veg_Com, Elev, 
                   LG_YSLB, WS, WSA, WDC, WDAC, KBDI, AT, DPT, RH, 
                   WBT, SDI) ~ FP_TSI , data = All) #Multivariate (Combination of all variables)
summary(Anova(ALL.lm), univariate = F, digits = 4)
summary(ALL.lm);ALL.lm

heplot(ALL.lm, variables = c('RBR_F1', 'TPI'))
heplot(ALL.lm, add=T, size="effect", col="darkgreen")

##### Stepwise Linear Regression ##### 
library(StepReg)

step.all <- stepwise(RBR_F1 ~ TPI + TWI + Slope + Aspect_C + Elev + LG_YSLB + 
                      WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                      WBT + SDI + Veg_Com + Soil,
                    data = All,
                    selection = c("bidirection"),
                    select = c("AIC"),
                    sle = 0.15,
                    sls = 0.05,
                    multivarStat = c("Pillai", 
                                     "Wilks", 
                                     "Hotelling-Lawley", 
                                     "Roy"),) 
# selection = c("forward", "backward", "bidirection", "score")
step.all; summary(step.all)
modelFitStat("AIC",step.all,"LeastSquare", cox = FALSE)

# Environmental
step.env <- stepwise(RBR_F1 ~ TPI + TWI + Slope + Aspect_C + Elev + LG_YSLB + 
                       WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                       WBT + SDI + Veg_Com + Soil + Veg_Com + Soil,
                     data = All,
                     selection = c("bidirection"),
                     select = c("AIC"),
                     sle = 0.15,
                     sls = 0.05,
                     multivarStat = c("Pillai", 
                                      "Wilks", 
                                      "Hotelling-Lawley", 
                                      "Roy"),)

##### Reduced Rank Regression #####
library(rrr)
library(dplyr)
library(GGally)

str(All)
All.rrr.y <- All[ , c('RBR_F1', 'LWBS', 'FP_TSI')]
All.rrr.x <- All[ , c('TPI', 'TWI','Soil','Slope', 'Aspect_C',
                      'Veg_Com','Elev', 'LG_YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 
                      'KBDI', 'AT', 'DPT', 'RH', 'WBT', 'SDI')]
GGally::ggcorr(All.rrr.x)
GGally::ggcorr(All.rrr.y)
x <- as.matrix(All.rrr.x)
y <- as.matrix(All.rrr.y)

rank_trace(x, y, plot = FALSE)
rank_trace(x, y, plot = TRUE) 
residuals(x, y, type = "identity", rank = "full", k = 0, plot = TRUE)

rrr(All.rrr.x, All.rrr.y, rank = "full", type= "identity")
rrr(All.rrr.x, All.rrr.y, rank = "full", type= "pca")

##### Linear Discriminant Analysis (LDA) #####
library(MASS)
set.seed(0123)
all.samp <- sample(c(TRUE, FALSE), nrow(All), replace=TRUE, prob=c(0.7,0.3))
Train.all <- subset(All, all.samp == TRUE)
Test.all <- subset(All, all.samp == FALSE)
x11()
pairs(~.,data=Train.all[,2:19],bg=as.numeric(Train.all$RF_RBR)+1,pch=21,upper.panel=NULL)
lda.all <- lda(RF_RBR~., Train.all); lda.all #LDA 
plot(lda.all,col=as.numeric(Train.all$RF_RBR)+1)
pred.all <- predict(lda.all)
tab.all <- table(pred.all$class,Train.all$RF_RBR); tab.all
prop.table(tab.all,1)
Unb.mean <- lda.all$means[1,]; Unb.mean #Project group centroids to LD1 axis.
Low.mean <- lda.all$means[2,]; Low.mean
Mod.mean <- lda.all$means[3,]; Mod.mean
Hi.mean <- lda.all$means[4,]; Hi.mean
LD1 <- lda.all$scaling[,1]; LD1
LD2 <- lda.all$scaling[,2]; LD2
LD3 <- lda.all$scaling[,3]; LD3
LD1.Unb <- sum(LD1*Unb.mean); LD1.Unb
LD1.Low <- sum(LD1*Low.mean); LD1.Low
LD1.Mod <- sum(LD1*Mod.mean); LD1.Mod
LD1.Hi <- sum(LD1*Hi.mean); LD1.Hi
m.all <- pred.all$x[1,1]-sum(LD1*Train.all[1,2:19]); 
x11()
plot(lda.all,col=as.numeric(Train.all$RF_RBR)+1)
points(c(LD1.Unb, LD1.Low, LD1.Mod, LD1.Hi)+m.all,c(-8,-8,-8,-8),pch=9,cex=1.5)
pred.new <- predict(lda.all,newdata=Test.all); pred.new #Allocate observations in TEST set
tab <- table(Test.all$RF_RBR,pred.new$class); tab # Classificaiton table
prop.table(tab,1) #Sensitivity and Specificity

##### Principal Component Analysis (PCA) ##### 
apply(All[,4:22],2,tapply,All$Location,mean) 
x11()
pairs(~.,data=All[,3:19],bg=as.numeric(All$FP_TSI)+1,pch=21,upper.panel=NULL) #Matrix scatter plot
cor(All[,4:22]) #correlation between the variables
pca.all <- princomp(All[,4:22],cor=TRUE); pca.all #Principal Component Analysis
var.pc.all <- pca.all$sdev^2; var.pc.all #eigen values and the proportion of variance explained.
prop.var.exp <- var.pc.all/sum(var.pc.all); prop.var.exp #Dividing each by the sum 
plot(pca.all,type="l",bg="red",pch=21,cex=2,main="",ylim=c(0,5))  #Scree plot
pca.all$loadings #Coefficient of PC
x.label <- paste("PC1 (",round(prop.var.exp[1]*100,1),"% Explained)",sep=""); x.label
y.label <- paste("PC2 (",round(prop.var.exp[2]*100,1),"% Explained)",sep=""); y.label
paste("PC (",round(prop.var.exp[1:10]*100,1),"% Explained)")
plot(pca.all$scores[,1],pca.all$scores[,2],pch=21,bg=as.numeric(All$FP_TSI)+1,
     xlab=x.label,ylab=y.label,cex=1.5,cex.lab=1.35,font.lab=2)
abline(v=0,lty=2); abline(h=0,lty=2)
legend(1,1.4,legend=as.character(levels(All$FP_TSI)),pch=21,
       pt.bg=c("red","green","blue","Yellow"),bty="n",cex=1.5)

# Plot the PCA
library(factoextra)
t_All <- All[ , c('RF_RBR','TPI', 'TWI','Slope', 'Asp_C', 'Elev', 
         'YSLB', 'WS', 'WSA', 'WDC', 'WDAC', 'KBDI', 'AT', 
         'DPT', 'RH', 'WBT', 'SDI')]
t_Env <- All[ , c('RF_RBR','TPI', 'TWI','Slope', 'Asp_C', 'Elev', 
                  'YSLB')]
t_Met <- All[ , c('RF_RBR','WS', 'WSA', 'WDC', 'WDAC', 'KBDI', 'AT', 
                  'DPT', 'RH', 'WBT', 'SDI')]

res.pca.all <- prcomp(t_All, scale = TRUE); res.pca.all# generate the principal components
res.pca.env <- prcomp(t_Env,  scale = TRUE);res.pca.env 
res.pca.met <- prcomp(t_Met,  scale = TRUE);res.pca.met
fviz_eig(res.pca.met, main='Met PCA - RBR') # create a scree plot, Change the PCA model for each set of Variables
fviz_pca_ind(res.pca.met, geom.ind = "point", pointshape = 21, 
             pointsize = 2,
             title = 'Met Variable PCA Plot',
             fill.ind = as.character(t_All$RF_RBR), 
             col.ind = "black", 
             palette = "jco", 
             addEllipses = TRUE,
             label = "var",
             col.var = "black",
             repel = TRUE,
             legend.title = "Burn Severity (RBR)") # visualise the clustering within individual samples
fviz_pca_var(res.pca.met, geom.ind = "point", pointshape = 21, 
             pointsize = 2,
             title = 'Met Variable PCA Plot',
             fill.ind = as.character(t_All$RF_RBR), 
             col.ind = "contrib", 
             palette = "jco", 
             addEllipses = TRUE,
             label = "var",
             col.var = "black",
             repel = FALSE,
             legend.title = "Burn Severity (RBR)") # visualise the relationships among the variables
fviz_pca_biplot(res.pca.met, geom.ind = "point", pointshape = 21, 
                pointsize = 2,
                title = 'Met Variable PCA Plot',
                fill.ind = as.character(t_All$RF_RBR), 
                col.ind = "#696969", 
                palette = "jco", 
                addEllipses = TRUE,
                label = "var",
                col.var = "black",
                repel = TRUE,
                legend.title = "Burn Severity (RBR)") # visualise the clustering in the individual samples and variables contributions

##### General Linear Model (GLM) #####
library(rsq) #rsq() 
library(qpcR) #AICc #akaike.weights()

glm.all <- glm(RBR_F1 ~ TPI + TWI + Slope + Asp_C + Elev + YSLB + 
                 WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                 WBT + SDI,
               data = All,
               family = gaussian(link = "identity")) #GLM
summary(glm.all); rsq(glm.all, adj=FALSE)

# Parsimonious Model Attempt 
PMod.1 <- glm(RBR_F1 ~ TPI + Slope + WS + WSA + KBDI + WBT + SDI,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.1); rsq(PMod.1, adj=FALSE)
PMod.2 <- glm(RBR_F1 ~ Slope + WS + WSA + KBDI + SDI,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.2); rsq(PMod.2, adj=FALSE)
PMod.3 <- glm(RBR_F1 ~ Slope + WSA + KBDI + SDI,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.3); rsq(PMod.3, adj=FALSE)
PMod.4 <- glm(RBR_F1 ~ Slope + KBDI + SDI,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.4); rsq(PMod.4, adj=FALSE)
PMod.5 <- glm(RBR_F1 ~ Slope + SDI,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.5); rsq(PMod.5, adj=FALSE)
PMod.6 <- glm(RBR_F1 ~ Slope,
              data = All,
              family = gaussian(link = "identity"))
summary(PMod.6); rsq(PMod.6, adj=FALSE)

##### Generalized Linear Mixed Model GLMM #####
library(lme4)
library(caret)

#Formula 
Fom <- 'RBR_F1 ~ TPI + TWI + Slope + Aspect_C + Elev + LG_YSLB + 
                 WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + WBT + SDI + 
                 (1|Veg_Com) + (1|Soil)'
ALL.g <- lmer(Fom, 
               data = All,
               start = c(Veg_Com = 1, Soil = 1)) 
summary(ALL.g)
print(ALL.g, correlation=TRUE)
findCorrelation(ALL.g)

##### Generalized Additive Model (GAM) #####
library(mgcv)

# Model
All.gam <- gam(RBR_F1 ~ s(TPI) + s(TWI) + s(Slope) + s(Asp_C) + s(Elev) + s(YSLB) + 
                 s(WS) + s(WSA) + s(WDC) + s(WDAC) + s(KBDI) + s(AT) + 
                 s(DPT) + s(RH) + s(WBT) + s(SDI),
               data = All, 
               method = 'REML') #Non-linear data is wrapped in a smooth term 's()'
summary(All.gam)
par(mfrow = c(2, 2)); gam.check(All.gam)
par(mfrow = c(1,1)); plot(All.gam)
summary(All.gam, cor = TRUE)$r.sq; AIC(All.gam) 
All.gam$coefficients

mm <- predict(All.gam, type = "lpmatrix")
smooth <- smoothCon(s(AT), data = All, absorb.cons = TRUE)
X <- smooth[[1]]$X
par(mfrow = c(1, 2))
matplot(All$RBR_F1, X, type = "l", main = "smoothCon()")
matplot(All$RBR_F1, mm[, -1], type = "l", main = "predict(gam_y)")

# Parsimonious Model Attempts
Pgam.1 <- gam(RBR_F1 ~ s(TPI) + s(Slope) + s(Elev) + s(WS) + 
                s(KBDI) + s(AT) + s(SDI),
            data = All, 
            method = 'REML')
par(mfrow = c(2, 2)); gam.check(Pgam.1)
par(mfrow = c(1,1)); plot(Pgam.1)
summary(Pgam.1); summary(Pgam.1, cor = TRUE)$r.sq; AIC(Pgam.1)
Pgam.2 <- gam(RBR_F1 ~ s(TPI) + s(Slope) + s(Elev) + s(WS) + s(KBDI) + s(SDI),
            data = All, 
            method = 'REML')
par(mfrow = c(2, 2)); gam.check(Pgam.2)
par(mfrow = c(1,1)); plot(PM.2)
summary(Pgam.2); summary(Pgam.2, cor = TRUE)$r.sq; AIC(Pgam.2)
Pgam.3 <- gam(RBR_F1 ~ s(Slope) + s(Elev) + s(WS) + s(KBDI) + s(SDI),
            data = All, 
            method = 'REML')
par(mfrow = c(2, 2)); gam.check(Pgam.3)
par(mfrow = c(1,1)); plot(Pgam.3)
summary(Pgam.3); summary(Pgam.3, cor = TRUE)$r.sq; AIC(Pgam.3)
Pgam.4 <- gam(RBR_F1 ~ s(Elev) + s(WS) + s(KBDI) + s(SDI),
              data = All, 
              method = 'REML')
par(mfrow = c(2, 2)); gam.check(Pgam.4)
par(mfrow = c(1,1)); plot(Pgam.4)
summary(Pgam.4); summary(Pgam.4, cor = TRUE)$r.sq; AIC(Pgam.4)
Pgam.5 <- gam(RBR_F1 ~ s(Elev) + s(KBDI) + s(SDI),
              data = All, 
              method = 'REML')
summary(Pgam.5); summary(Pgam.5, cor = TRUE)$r.sq; AIC(Pgam.5)
Pgam.6 <- gam(RBR_F1 ~ s(Elev) + s(SDI),
              data = All, 
              method = 'REML')
summary(Pgam.6); summary(Pgam.6, cor = TRUE)$r.sq; AIC(Pgam.6)
Pgam.7 <- gam(RBR_F1 ~ s(Elev),
              data = All, 
              method = 'REML')
summary(Pgam.7); summary(Pgam.7, cor = TRUE)$r.sq; AIC(Pgam.7)
Pgam.8 <- gam(RBR_F1 ~ s(SDI),
              data = All, 
              method = 'REML')
summary(Pgam.8); summary(Pgam.8, cor = TRUE)$r.sq; AIC(Pgam.8)

BS <- data.frame(
  FS = All$RBR_F1,
  Ele = All$Elev,
  predicted_values = predict(PM.6, newdata = All))

ggplot(BS, aes(x = FS)) +
  geom_point(aes(y = Ele), size = 1, alpha = 0.5) +
  geom_line(aes(y = predicted_values), colour = "red")

#Trial Models
simp.gam <- gam(RBR_F1 ~ s(KBDI, by = Soil) + Soil,
                data = All,
                method = 'REML') # 'by =' Can be used to increase R2 value, but not necessarily improve model accuracy AIC
simp.gam.2 <- gam(RBR_F1 ~ s(KBDI) + Soil,
                data = All,
                method = 'REML')
simp.gam; simp.gam.2
summary(simp.gam);simp.gam$coefficients
par(mfrow = c(1, 2))
plot(simp.gam); plot(simp.gam.2)

# Step wise method to determine a parsimonious model
library(gam)

step <- step.Gam(simp.gam,
         scope = list("A"= ~KBDI, "B"= ~s(KBDI) + Soil),
         scale = 'AIC',
         direction = 'both',
         trace = TRUE,
         keep = TRUE,
         steps = 1000)

# Environmental
Env.gam <- gam(RBR_F1 ~ s(TPI) + TWI + Slope + s(Aspect_C) + s(Elev) + 
                 s(LG_YSLB) + s(Soil) + s(Veg_Com), 
               data = Env)
Env.gam
par(mfrow = c(2,2));gam.check(Env.gam)
# Meteorological
Met.gam <- gam(RBR_F1 ~ s(WS) + s(WSA) + s(WDC) + s(WDAC) + s(KBDI) + 
                 AT + s(DPT) + s(RH) + WBT + s(SDI), 
               data = Met)
Met.gam
par(mfrow = c(2,2));gam.check(Met.gam)
##### Generalized Additive Mixed Model (GAMM) #####
library(mgcv)
library(lme4)

All.GAMM <- gamm(RBR_F1 ~ s(TPI) + TWI + Slope + s(Aspect_C) + s(Elev) + s(LG_YSLB) + 
                    s(WS) + s(WSA) + s(WDC) + s(WDAC) + s(KBDI) + AT + s(DPT) + s(RH) + WBT + 
                    s(SDI) + Veg_Com + s(Soil), 
                 data = All, 
                 family = gaussian(), 
                 method = "REML")
summary(All.GAMM); All.GAMM

All.bam = bam(RBR_F1 ~ s(TPI) + TWI + Slope + s(Aspect_C) + s(Elev) + s(LG_YSLB) + 
                s(WS) + s(WSA) + s(WDC) + s(WDAC) + s(KBDI) + AT + s(DPT) + s(RH) + WBT + 
                s(SDI) + Veg_Com + s(Soil), 
              data = All,
              discrete = FALSE)
summary(All.bam); All.bam

##### All Possible Subsets Regression #####
library(caret)
library(leaps)

BPS <- regsubsets(RBR_F1 ~ TPI + TWI + Slope + Aspect_C + Elev + LG_YSLB + 
                    WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                    WBT + SDI + Veg_Com + Soil,
                  data = All, 
                  nvmax = 10,
                  method = "exhaustive") #"exhaustive", "backward", "forward", "seqrep")
summary(BPS)
par(mfrow = c(1, 2))
plot(BPS, 
     main = "Best Possible Subset Regression Model - Exhaustive Selection Method", 
     scale = "r2") #"bic", "Cp", "adjr2", "r2"

##### Structural Equation Modelling (SEM) #####
library(dagitty) #Required to make a relationship diagram
library(ggdag) #Required to make a relationship diagram

Fire.gram <- dagitty('dag{
          Fire Severity [pos = "1,2"]  
          Veg Type [pos = "2,1"]
          Slope [pos = "3,1"]
          TWI [pos = "2.5,2"]
          Drought [pos = "1,3"]
          Soil [pos = "2,3"]
          Temp [pos = "1,4"]
          Aspect [pos = "3,4"]
          YSLB [pos = "2.5, 2"]
          Wind [pos = "1, 3"]
          RH [pos = "2, 4"]
          DPT [pos = "4, 4"]
          
          TWI -> Fire Severity
          YSLB -> Veg Type <-> Fire Severity
          YSLB -> Fire Severity
          Soil -> Veg Type
          Temp -> Wind -> Fire Severity
          Temp -> RH -> Fire Severity
          Temp -> Fire Severity
          Soil -> Fire Severity
          Drought -> Fire Severity
          Aspect -> Fire Severity
          Slope -> Fire Severity
          DPT -> Fire Severity
                     }')

plot(Fire.gram)
x11()
ggdag(Fire.gram)

# Models
library(lavaan)

mod.1 <- "RBR_F1 ~ TPI + TWI + Slope + Aspect_C + Elev + LG_YSLB + 
              WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + WBT + 
              SDI + Veg_Com + Soil"
sem.1 <- sem(mod.1, data = All)
varTable(sem.1)
summary(sem.1, fit.measures = TRUE, standardized = TRUE)

mod.2 <- 'FMC =~ TPI + TWI + WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                 WBT + SDI + Veg_Com + Soil
          RBR_F1 ~ FMC + Slope + Aspect_C + Elev + LG_YSLB'
sem.2 <- sem(mod.2, data = All)
varTable(sem.2)
summary(sem.2, fit.measures = TRUE, standardized = TRUE)

mod.3 <- 'FMC =~ TPI + TWI + WS + WSA + WDC + WDAC + KBDI + AT + DPT + RH + 
                 WBT + SDI + Veg_Com + Soil
          Drought =~ KBDI + SDI
          RBR_F1 ~ FMC + Drought + Slope + RH + TPI + SDI + Veg_Com + WBT'
sem.3 <- sem(mod.3, data = All)
varTable(sem.3)
summary(sem.3, fit.measures = TRUE, standardized = TRUE)

# All possible models
BPS.1 <- 'RBR_F1 ~ WBT'
BPS.sem.1 <- sem(BPS.1, data = All); summary(BPS.sem.1, fit.measures = TRUE, standardized = TRUE)
BPS.2 <- 'RBR_F1 ~ Slope + WBT'
BPS.sem.2 <- sem(BPS.2, data = All); summary(BPS.sem.2, fit.measures = TRUE, standardized = TRUE)
BPS.3 <- 'RBR_F1 ~ Slope + DPT + RH'
BPS.sem.3 <- sem(BPS.3, data = All); summary(BPS.sem.3, fit.measures = TRUE, standardized = TRUE)
BPS.4 <- 'RBR_F1 ~ Slope + KBDI + AT + SDI'
BPS.sem.4 <- sem(BPS.4, data = All); summary(BPS.sem.4, fit.measures = TRUE, standardized = TRUE)
BPS.5 <- 'RBR_F1 ~ Slope + KBDI + AT + SDI + Veg_Com'
BPS.sem.5 <- sem(BPS.5, data = All); summary(BPS.sem.5, fit.measures = TRUE, standardized = TRUE)
BPS.6 <- 'RBR_F1 ~ TPI + Slope + Elev + KBDI + AT + SDI'
BPS.sem.6 <- sem(BPS.6, data = All); summary(BPS.sem.6, fit.measures = TRUE, standardized = TRUE)
BPS.7 <- 'RBR_F1 ~ TPI + Slope + Elev + KBDI + AT + SDI + Veg_Com'
BPS.sem.7 <- sem(BPS.7, data = All); summary(BPS.sem.7, fit.measures = TRUE, standardized = TRUE)
BPS.8 <- 'RBR_F1 ~ TPI + Slope + Elev + LG_YSLB + KBDI + AT + SDI + Veg_Com'
BPS.sem.8 <- sem(BPS.8, data = All); summary(BPS.sem.8, fit.measures = TRUE, standardized = TRUE)
BPS.9 <- 'RBR_F1 ~ TPI + Slope + Elev + LG_YSLB + WDAC + KBDI + AT + SDI + Veg_Com'
BPS.sem.9 <- sem(BPS.9, data = All); summary(BPS.sem.9, fit.measures = TRUE, standardized = TRUE)
BPS.10 <- 'RBR_F1 ~ TPI + TWI + Slope + Elev + LG_YSLB + WDAC + KBDI + AT + SDI + Veg_Com'
BPS.sem.10 <- sem(BPS.10, data = All); summary(BPS.sem.10, fit.measures = TRUE, standardized = TRUE)

