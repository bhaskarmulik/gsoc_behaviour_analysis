from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from spacy.tokens import Doc


@dataclass
class GeospatialValidationResult:
    validated_locations: list[str]
    rejected_locations: list[str]
    notes: str


class GeospatialValidator(Protocol):
    def validate(self, doc: Doc) -> GeospatialValidationResult:
        ...


class NoOpGeospatialValidator:
    def validate(self, doc: Doc) -> GeospatialValidationResult:
        return GeospatialValidationResult(
            validated_locations=[],
            rejected_locations=[],
            notes="geospatial validation not configured",
        )

