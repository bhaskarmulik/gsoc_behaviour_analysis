import pytest

pytest.importorskip("ahocorasick")
pytest.importorskip("praw")
pytest.importorskip("pandas")
from gsoc_backend.services.scraper import clean_text


class DummyLemmatizer:
    def lemmatize(self, token: str) -> str:
        return token


def test_clean_text_uses_explicit_dependencies() -> None:
    result = clean_text(
        "Hello\nthere https://example.com and friends",
        stop_words={"and"},
        lemmatizer=DummyLemmatizer(),
    )
    assert "https://example.com" not in result
    assert "and" not in result.split()
