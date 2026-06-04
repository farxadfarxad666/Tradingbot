from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: str | Path = ".env", *, override: bool = True) -> None:
    """Load key=value pairs from `.env` into ``os.environ``.

    ``override=True`` (the new default) makes the .env file the authoritative
    source for the keys it declares. Previously the loader would silently
    skip any key already present in the parent process's env, which meant
    a long-running supervisor parent kept stale values forever: editing
    ``.env`` and restarting the supervisor only refreshed its children,
    while the parent (and any subprocess that inherited from it) kept
    whatever shell-set value was current at the supervisor's original
    launch. That broke OPENAI_MODEL updates and any other secret rotation.
    Pass ``override=False`` only when a shell-set value should win over
    .env (rare).
    """
    source = Path(path)
    if not source.exists():
        return
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
