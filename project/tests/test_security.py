"""Client keys and rate limits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import create_app
from src.api.security import RateLimiter, require_client
from src.config import Settings

DASHBOARD, ANALYST = "d" * 16, "a" * 16
KEYS = f"dashboard:{DASHBOARD}, analyst:{ANALYST}"


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def _client(clock: Clock, keys: str | None = KEYS, per_minute: int = 3) -> TestClient:
    app = FastAPI(dependencies=[Depends(require_client)])
    app.state.container = SimpleNamespace(
        settings=Settings(api_keys=keys), rate_limiter=RateLimiter(per_minute, clock))
    app.get("/")(lambda: "ok")
    return TestClient(app)


def _get(client: TestClient, key: str | None = None) -> int:
    return client.get("/", headers={"X-API-Key": key} if key else {}).status_code


# --- rate limiter -----------------------------------------------------------


def test_allowance_runs_out_then_refills_steadily(clock):
    limiter = RateLimiter(60, clock)
    assert [limiter.seconds_to_wait("a") for _ in range(60)] == [0.0] * 60
    assert limiter.seconds_to_wait("a") == pytest.approx(1.0)
    clock.now = 1.0
    assert limiter.seconds_to_wait("a") == 0.0
    assert limiter.seconds_to_wait("a") > 0


def test_no_double_allowance_around_a_new_minute(clock):
    limiter = RateLimiter(60, clock)
    clock.now = 59.9
    first = sum(limiter.seconds_to_wait("a") == 0 for _ in range(100))
    clock.now = 60.1
    second = sum(limiter.seconds_to_wait("a") == 0 for _ in range(100))
    assert first == 60 and second <= 1


def test_memory_is_bounded(clock, monkeypatch):
    monkeypatch.setattr("src.api.security._MAX_CALLERS", 5)
    limiter = RateLimiter(1, clock)
    for caller in range(50):
        limiter.seconds_to_wait(str(caller))
    assert len(limiter._buckets) == 5


# --- keys -------------------------------------------------------------------


def test_only_known_keys_get_in(clock):
    client = _client(clock, per_minute=100)
    assert _get(client, DASHBOARD) == _get(client, ANALYST) == 200
    for wrong in (None, "x" * 16, DASHBOARD[:-1], "dashboard"):
        assert _get(client, wrong) == 401


def test_each_client_has_its_own_limit(clock):
    client = _client(clock)
    assert [_get(client, DASHBOARD) for _ in range(4)] == [200, 200, 200, 429]
    assert _get(client, ANALYST) == 200
    response = client.get("/", headers={"X-API-Key": DASHBOARD})
    assert response.status_code == 429 and response.headers["Retry-After"] == "20"


def test_guessing_is_slowed_without_locking_out_a_real_client(clock):
    client = _client(clock)
    assert [_get(client, "guess") for _ in range(4)] == [401, 401, 401, 429]
    assert _get(client, DASHBOARD) == 200


def test_without_keys_the_api_is_open_but_still_limited(clock):
    client = _client(clock, keys="")
    assert [_get(client) for _ in range(4)] == [200, 200, 200, 429]


@pytest.mark.parametrize("bad", ["justakey", "name:short", f":{DASHBOARD}", KEYS + ",",
                                 f"a:{DASHBOARD},a:{ANALYST}"])
def test_unusable_keys_stop_the_service_without_being_printed(bad):
    with pytest.raises(ValidationError) as error:
        Settings(api_keys=bad)
    assert DASHBOARD not in str(error.value) and "short" not in str(error.value)


# --- the real app -----------------------------------------------------------


def test_production_refuses_to_start_open():
    with pytest.raises(RuntimeError, match="API_KEYS"):
        create_app(Settings(environment="production", api_keys=None))
    assert create_app(Settings(environment="production", api_keys=KEYS))


def test_every_route_but_health_needs_a_key(tmp_path):
    """Asks the app for its own routes, so a new one cannot be left open by mistake."""
    settings = Settings(api_keys=KEYS, model_path=tmp_path, history_path=tmp_path / "h.parquet",
                        live_orders_path=tmp_path / "orders.db", orders_api_key="o" * 16)
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/health").status_code == 200
        checked = 0
        for path, methods in client.get("/openapi.json").json()["paths"].items():
            if path == "/v1/health":
                continue
            for method in methods:
                url = path.replace("{customer_id}", "1").replace("{order_id}", "x")
                assert client.request(method, url).status_code == 401, (method, path)
                checked += 1
        assert checked >= 12


def test_dashboard_sends_its_key_and_keeps_it_out_of_logs():
    from app.api_client import AnalyticsApiClient

    client = AnalyticsApiClient("http://localhost", api_key=DASHBOARD)
    assert client._headers == {"X-API-Key": DASHBOARD}
    assert DASHBOARD not in repr(client)
