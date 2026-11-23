"""Repository smoke tests.

AI assistance: OpenAI Codex generated this initial test on November 22, 2026.
The student reviewed and accepted it as part of the repository scaffold.
"""

import process_sentinel


def test_package_has_version() -> None:
    """The installed package exposes a non-empty version string."""
    assert process_sentinel.__version__
