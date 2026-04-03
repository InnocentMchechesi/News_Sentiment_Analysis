# Sentiment Analysis of Financial News Headlines

Classify financial news headlines as **Positive**, **Neutral**, or **Negative** using classical NLP feature extraction (Bag-of-Words and TF-IDF) paired with two machine learning classifiers (Multinomial Naive Bayes and Logistic Regression). Includes SMOTE oversampling to handle class imbalance (bonus section).

---

## Table of Contents

- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Overview](#pipeline-overview)
- [Outputs](#outputs)
- [Results](#results)
- [Notes](#notes)

---

## Project Structure

```
.
├── financial_news_headlines_sentiment.csv   # Dataset (place here before running)
├── sentiment_analysis_financial_news.py     # Standalone Python script
├── Sentiment_Analysis_Financial_News_Headlines.ipynb  # Jupyter notebook
└── README.md
```

---

## Dataset

| Property | Value |
|---|---|
| Source | [subashgandyer/datasets on GitHub](https://raw.githubusercontent.com/subashgandyer/datasets/main/financial_news_headlines_sentiment.csv) |
| Rows | ~4,846 headlines |
| Columns | `sentiment` (positive / neutral / negative), `headline` (raw text) |
| Format | CSV, no header row, `latin-1` encoded |
| Class balance | Neutral ~59 %, Positive ~28 %, Negative ~13 % (imbalanced) |

Download the dataset and place it in the project root before running:

```bash
curl -o financial_news_headlines_sentiment.csv \
  https://raw.githubusercontent.com/subashgandyer/datasets/main/financial_news_headlines_sentiment.csv
```

---

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- scikit-learn
- imbalanced-learn

---

## Installation

```bash
# 1. Clone or download this project
git clone <your-repo-url>
cd <project-folder>

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install pandas numpy matplotlib scikit-learn imbalanced-learn

# 4. (Notebook only) Install Jupyter
pip install notebook
```

---

## Usage

### Python script

```bash
# Uses financial_news_headlines_sentiment.csv in the current directory
python sentiment_analysis_financial_news.py

# Custom dataset path
python sentiment_analysis_financial_news.py --data /path/to/your/file.csv
```

### Jupyter notebook

```bash
jupyter notebook Sentiment_Analysis_Financial_News_Headlines.ipynb
```

Run all cells top-to-bottom (`Kernel → Restart & Run All`). The notebook and script are functionally identical.

---

## Pipeline Overview

| Step | Section | Description |
|---|---|---|
| 1 | Download | Points to the dataset source / local path |
| 2 | Load | Reads CSV with `pandas`, applies `latin-1` encoding |
| 3 | EDA | Shape, nulls, class counts, bar/pie charts, word-count distributions |
| 4 | Clean | Lowercase → strip digits → remove punctuation → normalise whitespace → deduplicate → encode labels |
| 5 ⭐ | SMOTE *(bonus)* | Oversamples minority classes on TF-IDF vectors using `imblearn.SMOTE` |
| 6 | BoW | `CountVectorizer` — unigrams + bigrams, 5,000 features, English stop words |
| 7 | TF-IDF | `TfidfVectorizer` — unigrams + bigrams, 5,000 features, sublinear TF scaling |
| 8 | Split | Stratified 80 / 20 train-test split for both feature matrices |
| 9 | Classifier 1 | **Multinomial Naive Bayes** (`alpha=0.1`) — trained and evaluated on BoW and TF-IDF |
| 10 | Classifier 2 | **Logistic Regression** (`C=1.0`, `max_iter=1000`) — trained and evaluated on BoW and TF-IDF |
| 11 | Evaluation | Accuracy, classification report (precision / recall / F1), 2×2 confusion matrix grid |

### Text cleaning steps (Step 4)

1. Convert to lowercase
2. Remove all digits
3. Remove punctuation (`string.punctuation`)
4. Collapse and strip extra whitespace
5. Drop duplicate headlines
6. Drop rows with null values

### Label encoding

| Sentiment | Encoded label |
|---|---|
| negative | 0 |
| neutral | 1 |
| positive | 2 |

---

## Outputs

The script/notebook saves the following files to the working directory:

| File | Description |
|---|---|
| `eda_class_distribution.png` | Bar chart + pie chart of class distribution |
| `smote_distribution.png` | Class counts before and after SMOTE |
| `confusion_matrices.png` | 2×2 grid of confusion matrices for all model/feature combinations |

---

## Results

Expected accuracy on the 20 % held-out test set (results may vary slightly):

| Model | Features | Accuracy |
|---|---|---|
| Logistic Regression | TF-IDF | ~0.74 |
| Logistic Regression | BoW | ~0.73 |
| Naive Bayes | TF-IDF | ~0.69 |
| Naive Bayes | BoW | ~0.68 |

Logistic Regression with TF-IDF features consistently performs best on this dataset.

---

## Notes

- **SMOTE caveat:** In the notebook/script, SMOTE is demonstrated on the full feature matrix for visualisation purposes. In a production pipeline, SMOTE should be applied only to the training split to prevent data leakage.
- **Encoding:** The CSV uses `latin-1` encoding; using the default `utf-8` will raise a `UnicodeDecodeError`.
- **Sparse matrices:** Both `CountVectorizer` and `TfidfVectorizer` return scipy sparse matrices, which are compatible with all scikit-learn estimators used here.
- **Reproducibility:** A fixed `random_state=42` is used throughout for consistent results across runs.
