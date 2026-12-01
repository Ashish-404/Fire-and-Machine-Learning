
#  FIRE SUSCEPTIBILITY MAPPING WITH MACHINE LEARNING 

#  Models compared:
#     GLM  = logistic regression (statistical baseline)
#     RF   = random forest
#     XGB  = XGBoost (gradient boosting)
#     FR   = frequency ratio (bivariate statistical benchmark)
#     ENS  = ensemble (mean of GLM, RF and XGB probabilities)
#
#  Inputs : 19 WorldClim bioclimatic variables, DEM (-> elevation, slope,
#           northness, eastness), national land-cover map 2023, roads and settlements
#           (HDX), population raster, FIRMS Terra MODIS active-fire points
#           (Collection 6.1, 1 November 2000 to 1 November 2026).
#  Outputs: cleaned fire / non-fire points, multicollinearity tables, spatial
#           cross-validation metrics, variable importance, probability maps
#           for every model, and the final 5-class fire susceptibility map.

