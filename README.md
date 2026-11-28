# Machine Learning Engineer Internship

This repository contains my work for the ML Engineer internship task list: one task at each level (beginner, intermediate and advanced). All model development was done in Google Colab, and the notebooks are saved here with their outputs.

## Tasks completed

| Level | Task | Folder | Key result |
|---|---|---|---|
| Beginner | Boston House Price Prediction | [`task1-boston-house-prices`](task1-boston-house-prices) | Tuned Gradient Boosting, test R² 0.901 |
| Intermediate | Car Price Prediction with a Flask app | [`task2-car-price-prediction`](task2-car-price-prediction) | Pipeline model served through Flask, test R² 0.592 |
| Advanced | Language Model project (GPT-2) | [`task3-language-model`](task3-language-model) | GPT-2 perplexity 25.17 on WikiText-2, plus fine-tuning |

Each folder has its own README with the approach, results and run instructions.

## Task summaries

### Task 1: Boston House Price Prediction (Beginner)
Regression on the Boston housing dataset (506 rows, 13 features). I explored the data, compared several models with cross-validation, and tuned the best one (Gradient Boosting) with GridSearchCV.
- Test R² 0.901, RMSE 2.701, MAE 1.979, cross-validation R² 0.846.

### Task 2: Car Price Prediction with Flask (Intermediate)
Predicts the selling price of a used car from its details. I built a scikit-learn `Pipeline` (imputation, one-hot encoding, model), avoided data leakage by splitting before cleaning, and served the saved model through a Flask web form and a JSON API.
- Final tuned model: test R² 0.592, RMSE 3.242 lakhs, MAE 1.376 lakhs, with train R² 0.957.
- The gap between train and test scores shows overfitting on a small dataset (about 290 rows), which is discussed in the task README.

### Task 3: Language Model, GPT-2 (Advanced)
A step-by-step exploration of GPT-2: architecture, tokenization, next-token probabilities, decoding strategies, perplexity evaluation, a comparison of three model sizes, capability and bias probes, and a bonus fine-tuning experiment.

| Model | Perplexity (WikiText-2) | Speed (tokens/sec) |
|---|---|---|
| distilgpt2 | 39.26 | 164.0 |
| gpt2 | 25.17 | 98.2 |
| gpt2-medium | 18.46 | 53.2 |

- Fine-tuning distilgpt2 on Shakespeare reduced held-out perplexity from 53.31 to 31.44.

## Repository structure
```
ml-internship/
├── task1-boston-house-prices/
│   ├── data/
│   ├── model/boston_model.joblib
│   ├── notebooks/boston_house_price_prediction.ipynb
│   └── README.md
├── task2-car-price-prediction/
│   ├── data/
│   ├── model/car_price_model.joblib
│   ├── notebooks/car_price_prediction.ipynb
│   ├── templates/index.html
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
├── task3-language-model/
│   ├── notebooks/language_model_gpt2.ipynb
│   └── README.md
└── README.md
```

## How to run

**Notebooks (all three tasks):** open the notebook in [Google Colab](https://colab.research.google.com), upload the dataset from the task's `data/` folder when asked (Tasks 1 and 2), and run all cells. Task 3 needs a GPU: Runtime > Change runtime type > T4 GPU.

**Flask app (Task 2):**
```bash
cd task2-car-price-prediction
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000. The pinned scikit-learn version in `requirements.txt` matches the one used in Colab, which avoids problems when loading the saved model.

## Tools and libraries
Python, pandas, NumPy, scikit-learn, Matplotlib, Flask, joblib, PyTorch, Hugging Face Transformers and Datasets, Google Colab.

## What I learned
- The full ML workflow: data inspection, careful splitting, modelling, validation, tuning and saving a model.
- Why pipelines and leakage-free splits matter, and how to read overfitting from train versus test scores.
- How to take a trained model and serve it through a web app and an API.
- How language models work: tokenization, next-token probabilities, decoding strategies, perplexity, the quality versus speed trade-off between model sizes, and the limits and biases of a small pre-trained model.