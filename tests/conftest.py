from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    base = Path("data/runtime/test_tmp")
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{request.node.name}-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
