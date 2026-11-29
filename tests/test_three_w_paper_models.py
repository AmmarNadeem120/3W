"""Compatibility tests for the six untuned paper estimators."""

import numpy as np

from process_sentinel.three_w.paper_models import (
    ZeroContaminationIsolationForest,
    paper_classifiers,
)


def test_zero_contamination_matches_legacy_minimum_nominal_offset() -> None:
    rng = np.random.default_rng(387)
    normal = rng.normal(size=(30, 4))
    model = ZeroContaminationIsolationForest(
        contamination="auto", random_state=1
    ).fit(normal)

    assert model.offset_ == np.min(model.score_samples(normal))
    assert np.all(model.predict(normal) == 1)


def test_paper_factory_contains_exact_six_model_families() -> None:
    models = paper_classifiers(n_jobs=1)

    assert list(models) == [
        "One Class SVM - RBF",
        "One Class SVM - SIGMOID",
        "One Class SVM - POLY",
        "One Class SVM - LINEAR",
        "Isolation Forest",
        "Dummy",
    ]
