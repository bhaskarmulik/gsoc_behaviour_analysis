from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from spacy.language import Language
from spacy.matcher import PhraseMatcher

from gsoc_backend.config import Settings, get_settings
from gsoc_backend.constants import CRISIS_LEXICON, SEVERITY_LEXICON, TEMPORAL_LEXICON
from gsoc_backend.nlp import get_nlp
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient
from gsoc_backend.services.geospatial import GeospatialValidationResult, GeospatialValidator, NoOpGeospatialValidator


URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+")


@dataclass
class ScoreResult:
    cleaned_text: str
    vader_sentiment: str
    vader_title_sentiment: float
    vader_selftext_sentiment: float
    crisis_score: float
    temporal_score: float
    severity_score: float
    inference_score: float
    final_risk_score: float
    risk_classification: str
    crisis_words: list[str]
    temporal_dependencies: list[str]
    severity_dependencies: list[str]
    geospatial: GeospatialValidationResult
    embedding: list[float]


def map_similarity_to_risk_range(similarity: float, sensitivity: float = 4.5) -> float:
    return 1 + (2 / (1 + np.exp(-sensitivity * similarity)))


def calculate_risk_projection(text_embedding: np.ndarray, risk_axis_vec: np.ndarray) -> float:
    norm_text = np.linalg.norm(text_embedding)
    norm_axis = np.linalg.norm(risk_axis_vec)
    if norm_text == 0 or norm_axis == 0:
        return 0.0
    return float(np.dot(text_embedding, risk_axis_vec) / (norm_text * norm_axis))


def return_lexicon_score(word: str, lexicon: dict[str, int]) -> float:
    return lexicon.get(word, 0) / 10


def score_to_sentiment(score: float, threshold: float = 0.5) -> str:
    if score > threshold:
        return "positive"
    if score < -threshold:
        return "negative"
    return "neutral"


def strip_urls(text: str) -> str:
    return URL_PATTERN.sub("", text or "")


class RiskScoringService:
    def __init__(
        self,
        embedding_client: AsyncJinaEmbeddingClient,
        settings: Settings | None = None,
        nlp: Language | None = None,
        geospatial_validator: GeospatialValidator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_client = embedding_client
        self.nlp = nlp or get_nlp()
        self.geospatial_validator = geospatial_validator or NoOpGeospatialValidator()
        self.crisis_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.crisis_matcher.add("CrisisLexicon", [self.nlp.make_doc(phrase) for phrase in CRISIS_LEXICON])
        self.temporal_matcher = PhraseMatcher(self.nlp.vocab, attr="LEMMA")
        self.temporal_matcher.add("TemporalLexicon", [self.nlp(phrase) for phrase in TEMPORAL_LEXICON if " " in phrase])
        self.severity_matcher = PhraseMatcher(self.nlp.vocab, attr="LEMMA")
        self.severity_matcher.add("SeverityLexicon", [self.nlp(phrase) for phrase in SEVERITY_LEXICON if " " in phrase])
        self.sim_diff = self._load_sim_diff(self.settings.sim_diff_path)
        try:
            self.sentiment_analyzer = SentimentIntensityAnalyzer()
        except LookupError:  # pragma: no cover
            self.sentiment_analyzer = None

    @staticmethod
    def _load_sim_diff(path: Path) -> np.ndarray:
        return np.load(path, allow_pickle=False)

    def check_crisis_lexicon(self, text: str) -> tuple[list[str], object]:
        doc = self.nlp(text)
        matches = self.crisis_matcher(doc)
        found_words = [doc[start:end].text for _, start, end in matches]
        return found_words, doc

    def check_dependency_lexicons(
        self,
        doc,
        lexicon: dict[str, int],
        matcher: PhraseMatcher,
        crisis_words: list[str],
    ) -> list[str]:
        single_word_terms = {word for word in lexicon if " " not in word}
        crisis_lemmas = {word.lower() for word in crisis_words}
        found_words: list[str] = []

        for _, start, end in matcher(doc):
            matched_span = doc[start:end]
            if matched_span.root.head.lemma_.lower() in crisis_lemmas:
                found_words.append(matched_span.text)

        for token in doc:
            if token.lemma_.lower() in single_word_terms:
                found_words.append(token.text)

        return found_words

    def inference_basic_score_from_embedding(self, embedding: list[float]) -> float:
        text_embedding = np.asarray(embedding, dtype=float)
        similarity = calculate_risk_projection(text_embedding, self.sim_diff)
        return map_similarity_to_risk_range(similarity)

    def risk_classification(self, final_score: float) -> str:
        if final_score >= self.settings.risk_threshold_high:
            return "High Risk"
        if final_score <= self.settings.risk_threshold_low:
            return "Low Risk"
        return "Medium Risk"

    def _polarity(self, text: str) -> float:
        if self.sentiment_analyzer is None:
            return 0.0
        return float(self.sentiment_analyzer.polarity_scores(text)["compound"])

    async def score_texts(self, texts: list[str], titles: list[str] | None = None) -> list[ScoreResult]:
        cleaned_texts = [strip_urls(text) for text in texts]
        cleaned_titles = [strip_urls(title) for title in (titles or [""] * len(texts))]
        embeddings = await self.embedding_client.embed_texts(cleaned_texts)
        results: list[ScoreResult] = []

        for cleaned_text, cleaned_title, embedding in zip(cleaned_texts, cleaned_titles, embeddings, strict=True):
            crisis_words, doc = self.check_crisis_lexicon(cleaned_text)
            crisis_score = sum(return_lexicon_score(word, CRISIS_LEXICON) for word in crisis_words)
            temporal_dependencies = self.check_dependency_lexicons(doc, TEMPORAL_LEXICON, self.temporal_matcher, crisis_words)
            temporal_score = sum(return_lexicon_score(word, TEMPORAL_LEXICON) for word in temporal_dependencies)
            severity_dependencies = self.check_dependency_lexicons(doc, SEVERITY_LEXICON, self.severity_matcher, crisis_words)
            severity_sum = sum(return_lexicon_score(word, SEVERITY_LEXICON) for word in severity_dependencies)
            severity_score = float(np.reciprocal(severity_sum)) if severity_sum else 1.0
            inference_score = self.inference_basic_score_from_embedding(embedding)
            final_risk_score = float((inference_score * severity_score) + temporal_score + crisis_score)
            results.append(
                ScoreResult(
                    cleaned_text=cleaned_text,
                    vader_sentiment=score_to_sentiment(self._polarity(cleaned_text)),
                    vader_title_sentiment=self._polarity(cleaned_title),
                    vader_selftext_sentiment=self._polarity(cleaned_text),
                    crisis_score=crisis_score,
                    temporal_score=temporal_score,
                    severity_score=severity_score,
                    inference_score=inference_score,
                    final_risk_score=final_risk_score,
                    risk_classification=self.risk_classification(final_risk_score),
                    crisis_words=crisis_words,
                    temporal_dependencies=temporal_dependencies,
                    severity_dependencies=severity_dependencies,
                    geospatial=self.geospatial_validator.validate(doc),
                    embedding=embedding,
                )
            )
        return results

    @staticmethod
    def serialize_features(result: ScoreResult) -> dict:
        payload = asdict(result)
        payload["geospatial"] = asdict(result.geospatial)
        return payload
