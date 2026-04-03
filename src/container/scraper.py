import praw
import pandas as pd
from dotenv import load_dotenv
import os
import time
import ahocorasick
from logging import Logger
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
from typing import Annotated, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class RedditConfig:
    client_id: str
    client_secret: str
    user_agent: str
    username: str
    password: str


class RedditScrapper:

    def __init__(
        self,
        constants: Optional[RedditConfig],
        env_path: Optional[str] = None,
        logger: Optional[Logger] = None,
    ) -> None:

        if not env_path or constants:
            raise ValueError("No value provided for env_path or constants")

        # Load env
        if env_path:
            load_dotenv(dotenv_path=env_path)

        self.reddit = praw.Reddit(
            client_id=(constants.client_id if constants else None)
            or os.getenv("REDDIT_CLIENT_ID"),
            client_secret=(constants.client_secret if constants else None)
            or os.getenv("REDDIT_SECRET_KEY"),
            user_agent=(constants.user_agent if constants else None)
            or os.getenv("REDDIT_USER_AGENT"),
            username=(constants.username if constants else None)
            or os.getenv("REDDIT_USERNAME"),
            password=(constants.password if constants else None)
            or os.getenv("REDDIT_PASSWORD"),
        )

        self.stop_words = set(stopwords.words("english"))
        self.wordnet = WordNetLemmatizer()

        self.__keywords = [
            "depressed",
            "anxiety",
            "suicidal",
            "overwhelmed",
            "addiction help",
            "self-harm",
            "mental health",
            "panic attack",
            "mental breakdown",
            "intrusive thoughts",
            "exhausted emotionally",
            "burnout",
            "social anxiety",
            "imposter syndrome",
            "emotional numbness",
            "existential crisis",
            "depression",
            "drugs",
            "sober",
            "alcohol",
            "addiction",
            "substance abuse",
            "relapse",
            "withrawal",
            "alienated",
            "lonely",
            "isolated",
            "alone",
        ]

        self.__logger = logger or Logger("RedditBot")
        self.__subreddits = [
            "SuicideWatch",
            "Suicidalideations",
            "suicidaltendencies",
            "Suicidal_Comforters",
            "depression",
            "depression_help",
            "SubstanceAbuseHelp",
            "stopdrinking",
            "Anxiety",
            "Anxietyhelp",
            "AnxietyDepression",
        ]

    def __pattern_matching(self, text: str, keywords: List[str]) -> bool:

        # Build Aho-Corasick Trie
        trie = ahocorasick.Automaton()
        for idx, keyword in enumerate(keywords):
            trie.add_word(keyword, (idx, keyword))
        trie.make_automaton()

        matches = list(trie.iter(text))
        if matches:
            return True
        else:
            return False

    def __clean_text(self, text: str) -> str:
        text = text.replace("\n", " ")
        text = text.replace("\r", " ")
        text = text.replace("\t", " ")
        # remove all characters that are not ascii
        text = "".join([i if ord(i) < 128 else " " for i in text])
        # remove urls
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        # remove all stop words
        text = " ".join([word for word in text.split() if word not in self.stop_words])
        # lemmatize the words
        text = " ".join([self.wordnet.lemmatize(word) for word in text.split()])

        return text

    def scrape_reddit(
        self, logger: Logger, subreddits: Optional[List[str]] = None, limit: int = 100
    ) -> pd.DataFrame:
        # Dictionary to store the data
        data = list()
        seen_titles = set()

        if subreddits is None:
            subreddits = self.__subreddits

        for subreddit in subreddits:
            subreddit = self.reddit.subreddit(subreddit)

            try:
                for submission in subreddit.top(limit=limit, time_filter="all"):
                    text = submission.selftext.lower()
                    title = submission.title.lower()
                    if self.__pattern_matching(text, self.__keywords) and (
                        title not in seen_titles
                    ):
                        seen_titles.add(title)
                        data.append(
                            {
                                "title": self.__clean_text(title),
                                "score": submission.score,
                                "id": submission.id,
                                "subreddit": submission.subreddit,
                                "url": submission.url,
                                "num_comments": submission.num_comments,
                                "num_upvotes": submission.ups,
                                "selftext": self.__clean_text(text),
                                "created": submission.created,
                            }
                        )
                    else:
                        logger.info(
                            f"No matches found or already seen title: {submission.title} |||| The title already seen status : {title not in seen_titles}"
                        )
                time.sleep(1)
                for submission in subreddit.top(limit=100, time_filter="month"):
                    text = submission.selftext.lower()
                    title = submission.title.lower()
                    if self.__pattern_matching(text, self.__keywords) and (
                        title not in seen_titles
                    ):
                        seen_titles.add(title)
                        data.append(
                            {
                                "title": self.__clean_text(title),
                                "score": submission.score,
                                "id": submission.id,
                                "subreddit": submission.subreddit,
                                "url": submission.url,
                                "num_comments": submission.num_comments,
                                "num_upvotes": submission.ups,
                                "selftext": self.__clean_text(text),
                                "created": submission.created,
                            }
                        )
                    else:
                        logger.info(
                            f"No matches found or already seen title: {submission.title} |||| The title already seen status : {title not in seen_titles}"
                        )
                time.sleep(1)
                for submission in subreddit.hot(limit=limit):
                    text = submission.selftext.lower()
                    title = submission.title.lower()
                    if self.__pattern_matching(text, self.__keywords) and (
                        title not in seen_titles
                    ):
                        seen_titles.add(title)
                        data.append(
                            {
                                "title": self.__clean_text(title),
                                "score": submission.score,
                                "id": submission.id,
                                "subreddit": submission.subreddit,
                                "url": submission.url,
                                "num_comments": submission.num_comments,
                                "num_upvotes": submission.ups,
                                "selftext": self.__clean_text(text),
                                "created": submission.created,
                            }
                        )
                    else:
                        logger.info(
                            f"No matches found or already seen title: {submission.title} |||| The title already seen status : {title not in seen_titles}"
                        )
                time.sleep(1)
            except Exception as e:
                print(e)
                continue
        df = pd.DataFrame(
            data,
            columns=[
                "title",
                "score",
                "id",
                "subreddit",
                "url",
                "num_comments",
                "num_upvotes",
                "selftext",
                "created",
            ],
        )
        df["created"] = pd.to_datetime(df["created"], unit="s")
        return df
