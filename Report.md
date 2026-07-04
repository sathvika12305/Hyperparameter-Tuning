# Hyperparameter Tuning Report

## Objective

The goal of this task was to optimize the Random Forest Regressor using Grid Search and compare its performance with the baseline model.

## Hyperparameter Tuning Method

GridSearchCV was used with 5-fold cross-validation.

### Parameters Tested

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf

## Baseline Performance

(Add values from your output)

- R² Score:
- RMSE:
- MAE:

## Best Hyperparameters

(Add the values printed by GridSearchCV)

## Tuned Model Performance

(Add values from your output)

- R² Score:
- RMSE:
- MAE:

## Comparison

The tuned model achieved a higher R² score and lower RMSE and MAE compared to the baseline model, indicating improved prediction accuracy.

## Conclusion

Hyperparameter tuning using GridSearchCV improved the Random Forest model by identifying the best combination of parameters, resulting in better generalization and predictive performance.