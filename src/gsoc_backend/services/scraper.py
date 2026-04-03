from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from logging import Logger
import re
import time

import ahocorasick
import pandas as pd
import praw
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from gsoc_backend.config import Settings, get_settings


URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+")


@dataclass
class ScrapedPost:
    title: str
    score: int | None
    source_post_id: str
    subreddit: str
    url: str
    num_comments: int | None
    num_upvotes: int | None
    selftext: str
    created_at: datetime
    metadata: dict


def build_keyword_matcher(keywords: list[str] | tuple[str, ...]) -> ahocorasick.Automaton:
    trie = ahocorasick.Automaton()
    for idx, keyword in enumerate(keywords):
        trie.add_word(keyword, (idx, keyword))
    trie.make_automaton()
    return trie


def pattern_matching(text: str, matcher: ahocorasick.Automaton) -> bool:
    return any(True for _ in matcher.iter(text))


def default_stop_words() -> set[str]:
    try:
        return set(stopwords.words("english"))
    except LookupError:
        return {"a", "an", "the", "and", "or", "to", "is", "of"}


def clean_text(text: str, stop_words: set[str], lemmatizer: WordNetLemmatizer) -> str:
    normalized = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    normalized = "".join(char if ord(char) < 128 else " " for char in normalized)
    normalized = URL_PATTERN.sub("", normalized)
    tokens = [word for word in normalized.split() if word not in stop_words]

    cleaned_tokens: list[str] = []
    for token in tokens:
        try:
            cleaned_tokens.append(lemmatizer.lemmatize(token))
        except LookupError:
            cleaned_tokens.append(token)
    return " ".join(cleaned_tokens)


def build_reddit_client(settings: Settings | None = None) -> praw.Reddit:
    settings = settings or get_settings()
    return praw.Reddit(
        client_id=settings.reddit_client_id,
        client_secret=settings.reddit_client_secret,
        user_agent=settings.reddit_user_agent,
        username=settings.reddit_username,
        password=settings.reddit_password,
    )


class RedditScraperService:
    def __init__(
        self,
        reddit_client: praw.Reddit,
        keywords: list[str] | tuple[str, ...],
        stop_words: set[str] | None = None,
        lemmatizer: WordNetLemmatizer | None = None,
        logger: Logger | None = None,
        sleep_seconds: float = 1.0,
    ) -> None:
        self.reddit_client = reddit_client
        self.keywords = list(keywords)
        self.stop_words = stop_words or default_stop_words()
        self.lemmatizer = lemmatizer or WordNetLemmatizer()
        self.logger = logger
        self.sleep_seconds = sleep_seconds
        self.matcher = build_keyword_matcher(self.keywords)

    def _collect_listing(self, subreddit_name: str, mode: str, limit: int) -> list:
        subreddit = self.reddit_client.subreddit(subreddit_name)
        if mode == "top_all":
            return list(subreddit.top(limit=limit, time_filter="all"))
        if mode == "top_month":
            return list(subreddit.top(limit=limit, time_filter="month"))
        return list(subreddit.hot(limit=limit))

    def scrape_subreddits(self, subreddits: list[str], limit: int = 100) -> list[ScrapedPost]:
        scraped_posts: list[ScrapedPost] = []
        seen_titles: set[str] = set()

        for subreddit_name in subreddits:
            for mode in ("top_all", "top_month", "hot"):
                try:
                    for submission in self._collect_listing(subreddit_name, mode, limit):
                        text = (submission.selftext or "").lower()
                        title = (submission.title or "").lower()
                        if not pattern_matching(text, self.matcher) or title in seen_titles:
                            if self.logger:
                                self.logger.info("Skipped submission %s from %s", submission.id, subreddit_name)
                            continue

                        seen_titles.add(title)
                        scraped_posts.append(
                            ScrapedPost(
                                title=clean_text(title, self.stop_words, self.lemmatizer),
                                score=getattr(submission, "score", None),
                                source_post_id=submission.id,
                                subreddit=str(submission.subreddit),
                                url=submission.url,
                                num_comments=getattr(submission, "num_comments", None),
                                num_upvotes=getattr(submission, "ups", None),
                                selftext=clean_text(text, self.stop_words, self.lemmatizer),
                                created_at=datetime.utcfromtimestamp(submission.created),
                                metadata={"scrape_mode": mode},
                            )
                        )
                    time.sleep(self.sleep_seconds)
                except Exception as exc:  # pragma: no cover
                    if self.logger:
                        self.logger.exception("Failed to scrape %s via %s: %s", subreddit_name, mode, exc)
        return scraped_posts

    def scrape_to_dataframe(self, subreddits: list[str], limit: int = 100) -> pd.DataFrame:
        posts = self.scrape_subreddits(subreddits=subreddits, limit=limit)
        return pd.DataFrame(
            [
                {
                    "title": post.title,
                    "score": post.score,
                    "id": post.source_post_id,
                    "subreddit": post.subreddit,
                    "url": post.url,
                    "num_comments": post.num_comments,
                    "num_upvotes": post.num_upvotes,
                    "selftext": post.selftext,
                    "created": post.created_at,
                }
                for post in posts
            ]
        )

