"""Pytest configuration, sys.path wiring, dual-mode gates, and session-scoped mock workspace fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import sys

import pytest

E2E_DIR = Path(__file__).resolve().parent
if str(E2E_DIR) not in sys.path:
    sys.path.insert(0, str(E2E_DIR))

import helpers as H  # noqa: E402

H.configure_sys_path()


@pytest.fixture
def repo_root() -> Path:
    """Dynamically resolve target repository root per test call (never cached at import time)."""
    root = H.get_repo_root()
    H.configure_sys_path(root)
    return root


@pytest.fixture
def gallery_base_url() -> str:
    """Dynamically resolve target HTTP Range gallery base URL per test call."""
    return H.get_gallery_base_url()


@pytest.fixture(scope="session")
def tiny_media_templates(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """Synthesize tiny browser-valid H.264 yuv420p +faststart MP4s and JPEG templates once per session."""
    media_dir = tmp_path_factory.mktemp("e2e_if_media_templates")
    return H.make_synthetic_media_templates(media_dir)


@pytest.fixture(scope="session")
def complete_mock_repo(
    tmp_path_factory: pytest.TempPathFactory,
    tiny_media_templates: dict[str, bytes],
) -> Path:
    """Materialize a 100% contract-complete M1-M4 synthetic workspace once per session in <1s."""
    mock_root = tmp_path_factory.mktemp("e2e_if_complete_mock_repo")
    return H.build_complete_synthetic_if_workspace(mock_root, tiny_media_templates)


@pytest.fixture(scope="session")
def incomplete_mock_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Materialize a minimal pre-M1 workspace missing M1-M4 artifacts while keeping Manip baseline."""
    mock_root = tmp_path_factory.mktemp("e2e_if_incomplete_mock_repo")
    return H.build_incomplete_synthetic_if_workspace(mock_root)


@pytest.fixture(scope="session")
def mock_gallery_server(complete_mock_repo: Path) -> Iterator[str]:
    """Start an ephemeral Range HTTP server serving complete_mock_repo/runs on 127.0.0.1:0."""
    httpd, url = H.start_ephemeral_range_server(complete_mock_repo / "runs", strict_416=False)
    try:
        yield url
    finally:
        httpd.shutdown()
        httpd.server_close()
