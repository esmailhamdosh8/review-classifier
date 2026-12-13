# Movie Review Classifier

A small, end-to-end sentiment classifier for movie reviews, built on the Kaggle [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). It cleans the data, compares three TF-IDF models with cross-validation, evaluates the best one on a held-out test set, and exposes a validated `ReviewClassifier` class for predictions.

## Features

- **Careful data cleaning**: strips HTML such as `<br />`, drops empty rows, removes reviews that appear with conflicting labels, and de-duplicates the rest.
- **Review-aware text normalization**: HTML is stripped, text is lowercased and URLs become `urltoken`. Negation words like "not" are kept.
- **TF-IDF features** with unigrams and bigrams, `min_df=3` and sublinear term frequency. Bigrams let the model see phrases like "not good".
- **Three candidate models**, compared fairly with stratified 5-fold cross-validation:
  | Model | Notes |
  |---|---|
  | Multinomial Naive Bayes | `alpha=0.5` |
  | Logistic Regression | `C=10` |
  | Linear SVM | `C=0.5`, wrapped in `CalibratedClassifierCV` for probabilities |
- **Leak-free evaluation**: the model is chosen on the training split only; the test split is used once. The saved model is then retrained on all data.
- **Safe inference API** with input validation and a configurable decision threshold.

## Project structure

```
.
├── src/reviewclassifier/
│   ├── __init__.py               # exports ReviewClassifier
│   ├── data.py                   # strip_html, load_raw, clean, load_dataset
│   ├── model.py                  # normalize_text, make_vectorizer, build_candidates
│   ├── train.py                  # train(): CV, model selection, test evaluation, saving
│   └── classifier.py             # ReviewClassifier: load, predict, predict_many
├── data/raw/IMDB Dataset.csv     # Kaggle dataset
├── models/                       # created by training: model.joblib, metrics.json
├── demo.ipynb                    # notebook demo of every function
```

## Setup

pip3 install -r requirements.txt

Download `IMDB Dataset.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place it at `data/raw/IMDB Dataset.csv`. The file must have `review` and `sentiment` columns.

## Train

```python
from reviewclassifier.train import train

train(
    csv_path="data/raw/IMDB Dataset.csv",
    out_dir="models",
    model_file_name="model.joblib",
    metrics_file_name="metrics.json",
    threshold=0.5,   # positive if P(positive) >= threshold
    test_size=0.2,
    cv_folds=5,
    seed=42,
)
```

This writes the trained model bundle to `models/model.joblib` and the cross-validation and test metrics (accuracy, precision, recall, F1, ROC AUC, confusion matrix) to `models/metrics.json`. Cross-validating three models on ~50,000 reviews takes a few minutes.

## Predict

```python
from reviewclassifier import ReviewClassifier

rc = ReviewClassifier.load("models/model.joblib")

rc.predict("A wonderful film, I loved every minute")
# {'label': 'positive', 'is_positive': True, 'positive_probability': 0.97}

rc.predict_many(["Dull and far too long", "Superb acting"])
```

Each result contains `label`, `is_positive` and `positive_probability`. Inputs are validated: empty or whitespace-only text, non-strings, and texts over 20,000 characters raise a `ValueError`.

## How it works

1. **Clean**: strip HTML, normalize labels and whitespace, drop empty texts, drop texts with conflicting labels, then remove exact duplicates.
2. **Normalize**: strip HTML, lowercase, then replace URLs with a placeholder token.
3. **Vectorize**: TF-IDF over unigrams and bigrams, fitted inside each pipeline so no information leaks from validation or test data.
4. **Select**: stratified 5-fold cross-validation on the training split; the best model by accuracy wins (the classes are balanced, so accuracy is a fair score).
5. **Evaluate**: fit on the training split, score once on the test split.
6. **Ship**: retrain the winner on all data and save it together with its threshold and metrics.

## Notes

- A bag-of-words model cannot understand sarcasm, or a review that praises one thing and condemns another.
- The split is random, so reviews of the same movie can land in both train and test. Scores on completely new movies may be slightly lower.
- Models are saved with `joblib` (pickle). Only load model files you trust, and load them with the same scikit-learn version used for training.

## Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Maas et al., ACL 2011): 50,000 English movie reviews, half positive and half negative.
