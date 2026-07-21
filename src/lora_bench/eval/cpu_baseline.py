"""Real CPU baseline: TF-IDF + logistic regression intent classifier.

Pure scikit-learn, trains in well under a second on the German ticket dataset.
Produces genuinely measured numbers (no stub, no torch) and is fully testable.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Seeded so the fit is deterministic and the reported numbers reproduce exactly.
RANDOM_STATE = 42


class TfidfLogRegPredictor:
    """TF-IDF word+char n-grams into a multinomial logistic regression.

    Fits on the training split; `predict` returns intent labels for new texts.
    Named to plug straight into the existing eval runner / metrics.
    """

    name = "tfidf_logreg"

    def __init__(self) -> None:
        self._pipeline: Pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        min_df=1,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=10.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        self._fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> TfidfLogRegPredictor:
        if not texts:
            raise ValueError("cannot fit on empty training data")
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have equal length")
        self._pipeline.fit(texts, labels)
        self._fitted = True
        return self

    def predict(self, texts: list[str]) -> list[str]:
        if not self._fitted:
            raise RuntimeError("predictor must be fit before predict")
        return list(self._pipeline.predict(texts))
