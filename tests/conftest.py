# tests/conftest.py
# Registers custom pytest markers so they don't produce PytestUnknownMarkWarning.
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require the sentence-transformers model "
        "to be downloaded (~130 MB). Run with: pytest -m integration",
    )
