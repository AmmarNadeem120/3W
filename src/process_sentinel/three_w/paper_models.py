"""The six fixed, deliberately untuned Benchmark 2 classifiers."""

from __future__ import annotations

from collections.abc import Mapping

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


PAPER_SEED = 1


class ZeroContaminationIsolationForest(IsolationForest):
    """Modern estimator with scikit-learn 0.20's zero-contamination offset."""

    def fit(self, X, y=None, sample_weight=None):
        super().fit(X, y=y, sample_weight=sample_weight)
        # In the source notebook's scikit-learn version, behaviour='new' with
        # contamination=0 selected percentile zero of nominal score_samples.
        # Modern versions removed both options; contamination='auto' would use
        # a fixed -0.5 offset and is not numerically equivalent.
        self.offset_ = float(self.score_samples(X).min())
        return self


def paper_classifiers(*, n_jobs: int | None = None) -> Mapping[str, BaseEstimator]:
    """Construct fresh modern equivalents of the notebook estimators.

    Scikit-learn removed ``behaviour='new', contamination=0`` after version
    0.20. ``ZeroContaminationIsolationForest`` restores its nominal-score
    percentile-zero cutoff without consulting test data.
    """
    return {
        "One Class SVM - RBF": OneClassSVM(kernel="rbf", gamma="scale", nu=0.5),
        "One Class SVM - SIGMOID": OneClassSVM(
            kernel="sigmoid", gamma="scale", nu=0.5
        ),
        "One Class SVM - POLY": OneClassSVM(kernel="poly", gamma="scale", nu=0.5),
        "One Class SVM - LINEAR": OneClassSVM(
            kernel="linear", gamma="scale", nu=0.5
        ),
        "Isolation Forest": ZeroContaminationIsolationForest(
            n_jobs=n_jobs, contamination="auto", random_state=PAPER_SEED
        ),
        "Dummy": DummyClassifier(strategy="constant", constant=1),
    }
