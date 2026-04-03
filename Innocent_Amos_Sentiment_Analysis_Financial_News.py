"""
Innocent Amos Mchechesi
Sentiment Analysis of Financial News Headlines
===============================================
Classifies financial news headlines as Positive, Neutral, or Negative
using Bag-of-Words and TF-IDF features with Naive Bayes and Logistic
Regression classifiers.  Includes SMOTE for class imbalance (bonus).

Dataset:
    financial_news_headlines_sentiment.csv

Usage:
    python Innocent_Amos_Sentiment_Analysis_Financial_News.py
    Place the dataset in the same directory with the python script 

"""

import argparse
import re
import string
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE


# ── constants ──────────────────────────────────────────────────────────────
DEFAULT_DATA_PATH = 'financial_news_headlines_sentiment.csv'
LABEL_MAP         = {'positive': 2, 'neutral': 1, 'negative': 0}
TARGET_NAMES      = ['negative', 'neutral', 'positive']
RANDOM_STATE      = 42


# ── 1 & 2  Download / Load ─────────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV (no header: sentiment, headline)."""
    df = pd.read_csv(path, header=None, names=['sentiment', 'headline'],
                     encoding='latin-1')
    print(f'[LOAD] {len(df)} rows loaded from "{path}"')
    return df


# ── 3  EDA ─────────────────────────────────────────────────────────────────
def explore(df: pd.DataFrame) -> None:
    print('\n' + '=' * 55)
    print('EXPLORATORY DATA ANALYSIS')
    print('=' * 55)
    print(df.info())
    print(f'\nShape     : {df.shape}')
    print(f'Nulls     :\n{df.isnull().sum()}')
    print(f'Duplicates: {df.duplicated().sum()}')

    print('\n--- Sentiment distribution ---')
    counts = df['sentiment'].value_counts()
    print(counts)
    pct    = counts / len(df) * 100
    print(pct.round(2).astype(str) + ' %')

    # Headline lengths
    df['headline_length'] = df['headline'].astype(str).apply(len)
    df['word_count']      = df['headline'].astype(str).apply(
        lambda x: len(x.split()))
    print('\n--- Word-count stats by sentiment ---')
    print(df.groupby('sentiment')['word_count'].describe().round(2))

    # Plot distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(counts.index, counts.values,
                color=['#4CAF50', '#2196F3', '#F44336'])
    axes[0].set_title('Sentiment Class Distribution')
    axes[0].set_xlabel('Sentiment')
    axes[0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontweight='bold')

    axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                colors=['#4CAF50', '#2196F3', '#F44336'], startangle=140)
    axes[1].set_title('Sentiment Proportion')

    plt.tight_layout()
    plt.savefig('eda_class_distribution.png', dpi=150, bbox_inches='tight')
    print('[EDA] Saved eda_class_distribution.png')
    plt.show()


# ── 4  Clean ───────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print('\n' + '=' * 55)
    print('DATA CLEANING')
    print('=' * 55)
    df = df.copy()
    df['clean_headline'] = df['headline'].apply(clean_text)

    before = len(df)
    df.drop_duplicates(subset='clean_headline', inplace=True)
    df.dropna(subset=['clean_headline', 'sentiment'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f'Rows before: {before}  |  After dedup/dropna: {len(df)}')

    df['label'] = df['sentiment'].map(LABEL_MAP)
    print('Label distribution after cleaning:')
    print(df['label'].value_counts().rename(
        {0: 'negative', 1: 'neutral', 2: 'positive'}))
    return df


# ── 5  SMOTE  ───────────────────────────────────────────────────────
def apply_smote(X_sparse, y):
    print('\n' + '=' * 55)
    print('SMOTE – HANDLING CLASS IMBALANCE  (BONUS)')
    print('=' * 55)
    print('Before SMOTE:')
    print(pd.Series(y).value_counts())

    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_sparse, y)

    print('\nAfter SMOTE:')
    print(pd.Series(y_res).value_counts())

    # visualise
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    before_counts = pd.Series(y).value_counts().sort_index()
    after_counts  = pd.Series(y_res).value_counts().sort_index()
    colors = ['#F44336', '#2196F3', '#4CAF50']
    for ax, counts, title in zip(axes,
                                  [before_counts, after_counts],
                                  ['Before SMOTE', 'After SMOTE']):
        ax.bar(TARGET_NAMES, counts.values, color=colors)
        ax.set_title(title)
        ax.set_ylabel('Count')
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha='center')

    plt.suptitle('Class Distribution Before vs After SMOTE', fontsize=13)
    plt.tight_layout()
    plt.savefig('smote_distribution.png', dpi=150, bbox_inches='tight')
    print('[SMOTE] Saved smote_distribution.png')
    plt.show()
    return X_res, y_res


# ── 6  BoW ─────────────────────────────────────────────────────────────────
def build_bow(X_text):
    print('\n' + '=' * 55)
    print('BAG-OF-WORDS (BoW)')
    print('=' * 55)
    vec = CountVectorizer(max_features=5000, ngram_range=(1, 2),
                          stop_words='english')
    X_bow = vec.fit_transform(X_text)
    print(f'BoW matrix shape : {X_bow.shape}')
    print(f'Vocabulary size  : {len(vec.vocabulary_)}')
    return vec, X_bow


# ── 7  TF-IDF ──────────────────────────────────────────────────────────────
def build_tfidf(X_text):
    print('\n' + '=' * 55)
    print('TF-IDF')
    print('=' * 55)
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                          stop_words='english', sublinear_tf=True)
    X_tfidf = vec.fit_transform(X_text)
    print(f'TF-IDF matrix shape : {X_tfidf.shape}')
    feature_names = vec.get_feature_names_out()
    top_idx = np.asarray(X_tfidf.mean(axis=0)).ravel().argsort()[-10:][::-1]
    print(f'Top 10 TF-IDF terms : {[feature_names[i] for i in top_idx]}')
    return vec, X_tfidf


# ── 8  Train / test split ──────────────────────────────────────────────────
def split_data(X, y, label=''):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f'[SPLIT{label}]  Train: {X_train.shape}  |  Test: {X_test.shape}')
    return X_train, X_test, y_train, y_test


# ── 9 & 10  Classifiers ────────────────────────────────────────────────────
def train_and_evaluate(model, model_name, feat_name,
                        X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f'\n=== {model_name} + {feat_name} ===')
    print(f'Accuracy : {acc:.4f}')
    print(classification_report(y_test, y_pred, target_names=TARGET_NAMES))
    return y_pred, acc


# ── 11  Confusion matrices ─────────────────────────────────────────────────
def plot_confusion_matrices(configs):
    print('\n' + '=' * 55)
    print('CONFUSION MATRICES')
    print('=' * 55)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for ax, (title, y_true, y_pred) in zip(axes, configs):
        cm   = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=TARGET_NAMES)
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(title, fontsize=11, fontweight='bold')
    plt.suptitle('Confusion Matrices – All Model × Feature Combinations',
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
    print('[PLOT] Saved confusion_matrices.png')
    plt.show()


# ── main ───────────────────────────────────────────────────────────────────
def main(data_path: str = DEFAULT_DATA_PATH):
    # 1 & 2 – load
    df = load_dataset(data_path)

    # 3 – EDA
    explore(df)

    # 4 – clean
    df = clean_data(df)
    X  = df['clean_headline']
    y  = df['label']

    # 6 – BoW
    bow_vec, X_bow = build_bow(X)

    # 7 – TF-IDF
    tfidf_vec, X_tfidf = build_tfidf(X)

    # 5 – SMOTE (bonus) – applied on TF-IDF features
    X_tfidf_res, y_res = apply_smote(X_tfidf, y)

    # 8 – split (on original, un-SMOTE'd data)
    print('\n' + '=' * 55)
    print('TRAIN / TEST SPLITS')
    print('=' * 55)
    X_bow_tr,   X_bow_te,   y_bow_tr,   y_bow_te   = split_data(X_bow,   y, ' BoW')
    X_tfidf_tr, X_tfidf_te, y_tfidf_tr, y_tfidf_te = split_data(X_tfidf, y, ' TF-IDF')

    # 9 – Naive Bayes
    print('\n' + '=' * 55)
    print('CLASSIFIER 1 – MULTINOMIAL NAIVE BAYES')
    print('=' * 55)
    nb_bow   = MultinomialNB(alpha=0.1)
    nb_tfidf = MultinomialNB(alpha=0.1)
    y_pred_nb_bow,   acc_nb_bow   = train_and_evaluate(
        nb_bow,   'Naive Bayes', 'BoW',
        X_bow_tr, X_bow_te, y_bow_tr, y_bow_te)
    y_pred_nb_tfidf, acc_nb_tfidf = train_and_evaluate(
        nb_tfidf, 'Naive Bayes', 'TF-IDF',
        X_tfidf_tr, X_tfidf_te, y_tfidf_tr, y_tfidf_te)

    # 10 – Logistic Regression
    print('\n' + '=' * 55)
    print('CLASSIFIER 2 – LOGISTIC REGRESSION')
    print('=' * 55)
    lr_bow   = LogisticRegression(max_iter=1000, C=1.0,
                                  random_state=RANDOM_STATE)
    lr_tfidf = LogisticRegression(max_iter=1000, C=1.0,
                                  random_state=RANDOM_STATE)
    y_pred_lr_bow,   acc_lr_bow   = train_and_evaluate(
        lr_bow,   'Logistic Regression', 'BoW',
        X_bow_tr, X_bow_te, y_bow_tr, y_bow_te)
    y_pred_lr_tfidf, acc_lr_tfidf = train_and_evaluate(
        lr_tfidf, 'Logistic Regression', 'TF-IDF',
        X_tfidf_tr, X_tfidf_te, y_tfidf_tr, y_tfidf_te)

    # 11 – confusion matrices
    plot_confusion_matrices([
        ('Naive Bayes + BoW',           y_bow_te,   y_pred_nb_bow),
        ('Naive Bayes + TF-IDF',        y_tfidf_te, y_pred_nb_tfidf),
        ('Logistic Regression + BoW',   y_bow_te,   y_pred_lr_bow),
        ('Logistic Regression + TF-IDF',y_tfidf_te, y_pred_lr_tfidf),
    ])

    # Summary
    summary = pd.DataFrame([
        {'Model': 'Naive Bayes',         'Features': 'BoW',    'Accuracy': acc_nb_bow},
        {'Model': 'Naive Bayes',         'Features': 'TF-IDF', 'Accuracy': acc_nb_tfidf},
        {'Model': 'Logistic Regression', 'Features': 'BoW',    'Accuracy': acc_lr_bow},
        {'Model': 'Logistic Regression', 'Features': 'TF-IDF', 'Accuracy': acc_lr_tfidf},
    ])
    summary['Accuracy'] = summary['Accuracy'].round(4)
    print('\n' + '=' * 55)
    print('MODEL ACCURACY SUMMARY')
    print('=' * 55)
    print(summary.sort_values('Accuracy', ascending=False).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Financial News Headline Sentiment Analysis')
    parser.add_argument('--data', default=DEFAULT_DATA_PATH,
                        help='Path to the CSV dataset')
    args = parser.parse_args()
    main(data_path=args.data)
