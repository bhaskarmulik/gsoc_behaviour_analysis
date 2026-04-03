from __future__ import annotations

from functools import lru_cache

import spacy
from spacy.language import Language


@lru_cache(maxsize=1)
def get_nlp(model_name: str = "en_core_web_sm") -> Language:
    return spacy.load(model_name)

