# Task 1: Boston House Price Prediction (Beginner)

Predicting the median value of owner-occupied homes in Boston suburbs using regression models. The work was done in Google Colab.

## Objective
Build a regression model that estimates house prices (`MEDV`, in $1000s) from neighbourhood and housing features, and compare a few models to pick the best one.

## Dataset
- 506 rows and 14 columns: 13 input features plus the target `MEDV`.
- Features include crime rate (`CRIM`), average rooms per dwelling (`RM`), pupil-teacher ratio (`PTRATIO`), percentage of lower-status population (`LSTAT`), distance to employment centres (`DIS`), tax rate (`TAX`) and others.

## Approach
1. **Loading and inspection:** loaded the CSV into pandas, checked shape, data types, summary statistics and missing values.
2. **Exploratory analysis:** looked at the target distribution and at correlations between features and price (`LSTAT` and `RM` stood out).
3. **Preparation:** split the data into train and test sets, and scaled features where the model needed it.
4. **Modelling:** trained and compared several regression models, including Gradient Boosting, using R², MSE, RMSE and MAE.
5. **Validation:** used 5-fold cross-validation so the result does not depend on a single split.
6. **Tuning:** tuned the best model with GridSearchCV.
7. **Saving:** saved the final model with joblib.

## Results

Best model: **Gradient Boosting Regressor** (tuned).

| Metric | Value |
|---|---|
| Test R² | 0.901 |
| Test RMSE | 2.701 |
| Test MAE | 1.979 |
| Cross-validation R² | 0.846 |

Best parameters: `learning_rate=0.05`, `max_depth=3`, `n_estimators=300`, `subsample=0.8`.

## What I learned
- The full workflow matters as much as the model: inspect, split, train, validate, tune and save.
- Cross-validation gives a more trustworthy score than one train/test split.
- Tuning hyperparameters helped, but a sensible model choice made the bigger difference.

## Project structure
```
task1-boston-house-prices/
├── data/
├── model/
│   └── boston_model.joblib
├── notebooks/
│   └── boston_house_price_prediction.ipynb
└── README.md
```

## How to run
1. Open `notebooks/boston_house_price_prediction.ipynb` in Google Colab.
2. Upload the dataset from `data/` when the notebook asks for it.
3. Run all cells from top to bottom.

To reuse the saved model:
```python
import joblib
model = joblib.load("model/boston_model.joblib")
model.predict(X_new)   # X_new must have the same 13 feature columns used in training
```
Use the same scikit-learn version as in Colab to avoid load warnings.
