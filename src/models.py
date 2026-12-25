"""The object that is trained, saved and later loaded by the app."""
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

warnings.filterwarnings("ignore", message="X does not have valid feature names")   # harmless LightGBM notice


def word_tfidf(ngrams=(1, 1), max_features=50_000):
    # token_pattern: scikit-learn's default breaks Bangla words apart at vowel signs
    # (it does not count া, ি, ে ... as letters), so we split on spaces instead.
    return TfidfVectorizer(token_pattern=r"\S+", ngram_range=ngrams, min_df=3,
                           max_features=max_features, sublinear_tf=True, dtype=np.float32)


def char_tfidf():
    # Pieces of 3-5 characters inside words. Robust to spelling variants and to
    # the many endings a Bangla word can take.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                           max_features=150_000, sublinear_tf=True, dtype=np.float32)


def make_vectorizer(kind):
    if kind == "word":
        return word_tfidf()
    if kind == "word+char":
        return FeatureUnion([("word", word_tfidf((1, 2), 100_000)), ("char", char_tfidf())])
    raise ValueError(kind)


def raw_score(clf, X):
    """A number that is higher when the text looks more fake. Any scale."""
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    log_p = np.log(np.clip(clf.predict_proba(X), 1e-12, 1.0))
    return log_p[:, 1] - log_p[:, 0]


class NewsClassifier:
    """TF-IDF + classifier + calibration, so that texts go in and probabilities come out."""

    def __init__(self, key, features, params, vectorizer, clf):
        self.key, self.features, self.params = key, features, params
        self.vectorizer, self.clf = vectorizer, clf

    def calibrate(self, scores, y):
        """Platt scaling: learn, on VALIDATION data, how a raw score maps to a probability.

        This gives every model an honest confidence value on the same 0-1 scale, and lets
        us use the same simple rule for all of them: fake if the probability is >= 0.5.
        """
        self.mean, self.std = float(scores.mean()), float(scores.std() or 1.0)
        self.platt = LogisticRegression(C=1e6).fit(((scores - self.mean) / self.std).reshape(-1, 1), y)
        return self

    def proba_from_scores(self, scores):
        return self.platt.predict_proba(((scores - self.mean) / self.std).reshape(-1, 1))[:, 1]

    def prob_fake(self, texts):
        return self.proba_from_scores(raw_score(self.clf, self.vectorizer.transform(texts)))
