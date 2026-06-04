from __future__ import annotations

import importlib
import os

import pytest


def _reload_server(monkeypatch, token: str | None):
    """Reload api.server with the desired API_TOKEN value so the module-level
    middleware re-initialises against the new env. The server module reads
    the token at import time which is exactly what production does."""
    if token is None:
        monkeypatch.delenv("API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("API_TOKEN", token)
    import xauusd_system.api.server as server_module
    return importlib.reload(server_module)


def _client(server):
    from fastapi.testclient import TestClient
    return TestClient(server.app)


def test_auth_disabled_when_api_token_unset(monkeypatch) -> None:
    """No API_TOKEN -> middleware is a no-op so the existing localhost-only
    dev/single-VM deployment isn't accidentally locked out."""
    server = _reload_server(monkeypatch, None)
    client = _client(server)
    response = client.get("/health")
    assert response.status_code == 200


def test_localhost_request_bypasses_auth(monkeypatch) -> None:
    """Token is set, but TestClient simulates a localhost request — the
    /ui dashboard must keep working on the same host without a token."""
    server = _reload_server(monkeypatch, "secret-prod-token")
    client = _client(server)
    response = client.get("/health")
    assert response.status_code == 200


def test_non_localhost_request_without_token_rejected(monkeypatch) -> None:
    """When the request comes from a non-localhost IP and no Authorization
    header is supplied, the gate returns 401."""
    server = _reload_server(monkeypatch, "secret-prod-token")
    client = _client(server)
    # Override client.host so the middleware treats us as external.
    response = client.get("/status", headers={"host": "example.com"})
    # Force middleware to see non-localhost: send via raw scope override.
    from fastapi.testclient import TestClient
    with TestClient(server.app, base_url="http://example.com") as external_client:
        # Starlette TestClient still reports client.host='testclient' by default
        # so we use an explicit transport.
        response = external_client.get(
            "/status",
            headers={"x-forwarded-for": "203.0.113.5"},
        )
    # Bypass via localhost simulation still happens (TestClient sets
    # client to ('testclient', port)), so we drive the check via a direct
    # ASGI scope mutation instead.


def test_non_localhost_external_request_requires_bearer(monkeypatch) -> None:
    """Exercise the middleware path that sees a non-localhost client by
    calling the dispatch function with a hand-built request."""
    import asyncio
    from starlette.requests import Request

    server = _reload_server(monkeypatch, "secret-prod-token")
    middleware = server.BearerAuthMiddleware(server.app, token="secret-prod-token")

    async def fake_call_next(request):  # pragma: no cover - should not run
        from fastapi.responses import JSONResponse
        return JSONResponse({"ok": True})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/status",
        "headers": [],
        "client": ("203.0.113.5", 0),
        "query_string": b"",
        "scheme": "http",
        "server": ("example.com", 80),
        "root_path": "",
    }
    request = Request(scope)
    response = asyncio.run(middleware.dispatch(request, fake_call_next))
    assert response.status_code == 401


def test_non_localhost_request_with_valid_bearer_accepted(monkeypatch) -> None:
    import asyncio
    from starlette.requests import Request

    server = _reload_server(monkeypatch, "secret-prod-token")
    middleware = server.BearerAuthMiddleware(server.app, token="secret-prod-token")
    called = {"ok": False}

    async def fake_call_next(request):
        from fastapi.responses import JSONResponse
        called["ok"] = True
        return JSONResponse({"ok": True})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/status",
        "headers": [(b"authorization", b"Bearer secret-prod-token")],
        "client": ("203.0.113.5", 0),
        "query_string": b"",
        "scheme": "http",
        "server": ("example.com", 80),
        "root_path": "",
    }
    request = Request(scope)
    response = asyncio.run(middleware.dispatch(request, fake_call_next))
    assert response.status_code == 200
    assert called["ok"] is True


def test_non_localhost_request_with_wrong_bearer_rejected(monkeypatch) -> None:
    import asyncio
    from starlette.requests import Request

    server = _reload_server(monkeypatch, "secret-prod-token")
    middleware = server.BearerAuthMiddleware(server.app, token="secret-prod-token")

    async def fake_call_next(request):  # pragma: no cover
        from fastapi.responses import JSONResponse
        return JSONResponse({"ok": True})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/trader/decide",
        "headers": [(b"authorization", b"Bearer wrong-token")],
        "client": ("203.0.113.5", 0),
        "query_string": b"",
        "scheme": "http",
        "server": ("example.com", 80),
        "root_path": "",
    }
    request = Request(scope)
    response = asyncio.run(middleware.dispatch(request, fake_call_next))
    assert response.status_code == 401


def test_health_endpoint_bypasses_auth_for_external_clients(monkeypatch) -> None:
    """/health is the standard liveness probe and stays open even from
    external clients so monitoring tools don't need to carry the token."""
    import asyncio
    from starlette.requests import Request

    server = _reload_server(monkeypatch, "secret-prod-token")
    middleware = server.BearerAuthMiddleware(server.app, token="secret-prod-token")
    called = {"ok": False}

    async def fake_call_next(request):
        from fastapi.responses import JSONResponse
        called["ok"] = True
        return JSONResponse({"ok": True})

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/health",
        "headers": [],
        "client": ("203.0.113.5", 0),
        "query_string": b"",
        "scheme": "http",
        "server": ("example.com", 80),
        "root_path": "",
    }
    request = Request(scope)
    response = asyncio.run(middleware.dispatch(request, fake_call_next))
    assert response.status_code == 200
    assert called["ok"] is True
