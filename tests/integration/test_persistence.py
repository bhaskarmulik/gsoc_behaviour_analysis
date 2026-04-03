from __future__ import annotations

import pytest

pytest.importorskip("sqlalchemy")

from gsoc_backend.database import Base, get_engine
from gsoc_backend.models import RawPost, ScoredPost
from gsoc_backend.services.persistence import search_similar_posts


def test_similarity_search_ranks_results(session):  # type: ignore[no-untyped-def]
    raw_post = RawPost(
        source="reddit",
        source_post_id="abc",
        subreddit="test",
        title="title",
        selftext="body",
        url="https://example.com",
        created_at=__import__("datetime").datetime.utcnow(),
        metadata_json={},
    )
    session.add(raw_post)
    session.flush()
    session.add(
        ScoredPost(
            raw_post_id=raw_post.id,
            cleaned_title="title",
            cleaned_selftext="body",
            vader_title_sentiment=0.0,
            vader_selftext_sentiment=0.0,
            vader_sentiment="neutral",
            crisis_score=0.0,
            temporal_score=0.0,
            severity_score=1.0,
            inference_score=2.0,
            final_risk_score=2.0,
            risk_classification="Medium Risk",
            scoring_version="v1",
            feature_payload={},
            geospatial_payload={},
            embedding=[1.0, 0.0],
        )
    )
    session.commit()
    results = search_similar_posts(session, [1.0, 0.0], limit=1)
    assert results[0].source_post_id == "abc"


@pytest.fixture
def session():  # type: ignore[no-untyped-def]
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    session_cls = __import__("sqlalchemy.orm").orm.sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = session_cls()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
