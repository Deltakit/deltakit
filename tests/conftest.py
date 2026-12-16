# (c) Copyright Riverlane 2020-2025.
"""Shared pytest fixtures for the deltakit test suite."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def git_root():
    """Provide the root directory of the repository.

    Returns:
        The root directory of the repository.
    """
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def reference_data_dir(git_root: Path):
    """Provide the directory containing reference data for tests.

    Args:
        git_root: Root directory of the repository.

    Returns:
        The reference data directory.
    """
    return git_root / "tests" / "reference_data"
