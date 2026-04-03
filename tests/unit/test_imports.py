import importlib

import pytest


def test_modules_import_without_side_effects() -> None:
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("spacy")
    importlib.import_module("gsoc_backend.services.scraper")
    importlib.import_module("gsoc_backend.services.scoring")
    pytest.importorskip("fastapi")
    importlib.import_module("gsoc_backend.api.app")
