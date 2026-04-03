import pytest
import numpy as np

pytest.importorskip("nltk")
pytest.importorskip("spacy")

from gsoc_backend.services.scoring import calculate_risk_projection, map_similarity_to_risk_range, score_to_sentiment


def test_risk_projection_handles_unit_vectors() -> None:
    projection = calculate_risk_projection(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert projection == 1.0


def test_similarity_mapping_stays_in_expected_range() -> None:
    value = map_similarity_to_risk_range(0.0)
    assert 1.0 < value < 3.0


def test_sentiment_bucket_boundaries() -> None:
    assert score_to_sentiment(0.6) == "positive"
    assert score_to_sentiment(-0.6) == "negative"
    assert score_to_sentiment(0.0) == "neutral"
