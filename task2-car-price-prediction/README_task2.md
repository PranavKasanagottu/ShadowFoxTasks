# Task 2: Car Price Prediction with Flask App (Intermediate)

Predicting the selling price of a used car from its details, and serving the trained model through a small Flask web app. Model development was done in Google Colab.

## Objective
Build a regression pipeline that estimates a used car's selling price (in lakhs) and deploy it as a simple web form and JSON API.

## Dataset
Used-car listings with these columns:

| Column | Meaning |
|---|---|
| `Car_Name` | Model name (dropped, too many unique values) |
| `Year` | Year of purchase (converted to `Car_Age`) |
| `Selling_Price` | **Target**, in lakhs |
| `Present_Price` | Current showroom price, in lakhs |
| `Kms_Driven` | Distance driven |
| `Fuel_Type` | Petrol / Diesel / CNG |
| `Seller_Type` | Dealer / Individual |
| `Transmission` | Manual / Automatic |
| `Owner` | Number of previous owners |

## Approach
1. Removed duplicate rows and **split the data before any fitting** so nothing from the test set leaks into training.
2. Engineered `Car_Age = reference year - Year`, then dropped `Car_Name` and `Year`.
3. Built a scikit-learn `Pipeline` with a `ColumnTransformer`:
   - numeric columns: median imputation
   - categorical columns: most-frequent imputation, then `OneHotEncoder(handle_unknown='ignore')`
4. Compared Linear Regression, Random Forest and Gradient Boosting using 5-fold cross-validation and a held-out test set.
5. Tuned the best candidate with GridSearchCV and evaluated it on the test set.
6. Saved the **entire pipeline** with joblib, so preprocessing and model travel together.

## Results

Model comparison before tuning:

| Model | CV R² | Test R² | Test RMSE | Test MAE |
|---|---|---|---|---|
| Gradient Boosting | 0.856 | 0.761 | 2.484 | 1.122 |
| Linear Regression | 0.869 | 0.753 | 2.524 | 1.473 |
| Random Forest | 0.873 | 0.469 | 3.699 | 1.530 |

Final tuned model:

| Metric | Value |
|---|---|
| Train R² | 0.957 |
| Test R² | 0.592 |
| Test RMSE | 3.242 lakhs |
| Test MAE | 1.376 lakhs |

### Limitations
- The dataset is small (about 290 rows after removing duplicates), so the test set has only around 58 cars.
- Train R² (0.957) is much higher than test R² (0.592), which shows overfitting. A few expensive cars have a large effect on the test error, and tree models cannot predict above the prices they saw in training.
- Ideas for improvement: a log-transformed target, more data, and stronger regularisation.

## Flask app

![App screenshot](screenshot.png)

The app has a web form and a JSON endpoint.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Shows the input form |
| `/predict` | POST | Takes the form values and shows the predicted price |
| `/api/predict` | POST | Takes JSON and returns the predicted price |

Example API call:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"present_price":9.5,"year":2016,"kms_driven":40000,"owner":0,"fuel_type":"Petrol","seller_type":"Dealer","transmission":"Manual"}'
```
Response:
```json
{"predicted_price_lakhs": 5.4}
```
(The value above is only an example of the response format.)

## Project structure
```
task2-car-price-prediction/
├── app.py
├── requirements.txt
├── screenshot.png
├── data/
├── model/
│   └── car_price_model.joblib
├── notebooks/
│   └── car_price_prediction.ipynb
├── templates/
│   └── index.html
└── README.md
```

## How to run

**Model training:** open `notebooks/car_price_prediction.ipynb` in Google Colab, upload the dataset from `data/` and run all cells.

**Web app (locally):**
```bash
cd task2-car-price-prediction
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000 in a browser.

The model was trained in Colab, so `requirements.txt` pins the same scikit-learn version to avoid compatibility problems when loading the `.joblib` file.

## What I learned
- Putting preprocessing and the model in one pipeline means the app needs no separate preprocessing code, and prevents training/serving mismatches.
- Splitting before cleaning avoids data leakage.
- A high cross-validation score does not guarantee a high test score on a small dataset. Checking train versus test scores exposed the overfitting.
- How to take a trained model and serve it as a form and an API with Flask.
