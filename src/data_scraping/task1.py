from __future__ import annotations

from logging import FileHandler, Formatter, Logger

from gsoc_backend.config import DATA_DIR, get_settings
from gsoc_backend.constants import DEFAULT_SUBREDDITS
from gsoc_backend.database import init_database, session_scope
from gsoc_backend.services.persistence import upsert_raw_posts
from gsoc_backend.services.scraper import RedditScraperService, build_reddit_client


def build_logger() -> Logger:
    logger = Logger("RedditBot")
    handler = FileHandler(DATA_DIR / "reddit_log.log")
    handler.setFormatter(Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    return logger


def main() -> None:
    settings = get_settings()
    init_database()
    scraper = RedditScraperService(
        reddit_client=build_reddit_client(settings),
        keywords=settings.default_keywords,
        logger=build_logger(),
    )
    scraped_posts = scraper.scrape_subreddits(list(DEFAULT_SUBREDDITS))
    with session_scope() as session:
        persisted = upsert_raw_posts(session, scraped_posts)
    print(f"Ingested {len(persisted)} posts into the database")


if __name__ == "__main__":
    main()
