# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import ratelimit
from src.main import create_app
from src.ratelimit import Budget, RateLimits
from src.settings import Settings, SettingsError
from tests.fake_agent import SECRET


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _session(iss: str, sub: str) -> str:
    claims = base64.urlsafe_b64encode(json.dumps({"iss": iss, "sub": sub}).encode())
    return f"e30.{claims.decode().rstrip('=')}.sig"


def _client(clock: Clock, **limits) -> TestClient:
    app = FastAPI()
    settings = {"per_caller": 5, "chat_per_caller": 2, "chat_total": 3, **limits}
    app.middleware("http")(RateLimits(clock=clock, **settings))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/cart/{token}")
    def cart(token: str):
        return {"token": token}

    @app.post("/poppy/conversations")
    def start():
        return {"started": True}

    @app.post("/poppy/conversations/{conversation_id}/messages")
    def message(conversation_id: str):
        return {"sent": conversation_id}

    @app.post("/poppy/conversations/{conversation_id}/close")
    def close(conversation_id: str):
        return {"closed": conversation_id}

    return TestClient(app)


def test_a_budget_refuses_past_its_limit_until_the_oldest_request_is_a_minute_old():
    clock = Clock()
    budget = Budget(2, clock)

    assert budget.wait("a") == 0
    clock.now += 10
    assert budget.wait("a") == 0
    clock.now += 5

    assert budget.wait("a") == pytest.approx(45)
    assert budget.wait("b") == 0
    clock.now += 45
    assert budget.wait("a") == 0


def test_a_refused_request_does_not_use_the_budget():
    clock = Clock()
    budget = Budget(1, clock)
    budget.wait("a")

    for _ in range(5):
        clock.now += 10
        budget.wait("a")

    clock.now += 10
    assert budget.wait("a") == 0


def test_idle_callers_are_forgotten_once_many_are_tracked(monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_TRACKED", 3)
    clock = Clock()
    budget = Budget(1, clock)
    for caller in "abc":
        budget.wait(caller)
    clock.now += 61

    budget.wait("d")

    assert set(budget._seen) == {"d"}


def test_a_caller_past_its_budget_gets_429_with_retry_after():
    client = _client(Clock())
    for _ in range(5):
        assert client.get("/cart/t").status_code == 200

    response = client.get("/cart/t")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert response.json()["error"] == "rate_limited"


def test_health_is_never_limited():
    client = _client(Clock(), per_caller=1)
    client.get("/cart/t")

    assert all(client.get("/health").status_code == 200 for _ in range(5))


def test_messages_to_the_assistant_have_a_smaller_budget():
    client = _client(Clock())

    statuses = [client.post("/poppy/conversations/c1/messages").status_code for _ in range(3)]

    assert statuses == [200, 200, 429]
    assert client.post("/poppy/conversations/c1/close").status_code == 200
    assert client.get("/cart/t").status_code == 200


def test_starting_a_conversation_counts_as_a_message():
    client = _client(Clock())
    client.post("/poppy/conversations")
    client.post("/poppy/conversations/c1/messages")

    assert client.post("/poppy/conversations").status_code == 429


def test_each_shopper_of_a_personal_agent_has_its_own_budget():
    client = _client(Clock())
    ana = {"Poppy-Session": _session("https://agent.example", "ana")}
    ben = {"Poppy-Session": _session("https://agent.example", "ben")}
    for _ in range(2):
        client.post("/poppy/conversations/c1/messages", headers=ana)

    assert client.post("/poppy/conversations/c1/messages", headers=ana).status_code == 429
    assert client.post("/poppy/conversations/c2/messages", headers=ben).status_code == 200


def test_the_store_wide_message_budget_holds_however_many_shoppers_there_are():
    client = _client(Clock())
    statuses = [
        client.post(
            "/poppy/conversations/c/messages",
            headers={"Poppy-Session": _session("https://agent.example", f"s{n}")},
        ).status_code
        for n in range(4)
    ]

    assert statuses == [200, 200, 200, 429]


def test_a_session_that_does_not_decode_falls_back_to_the_address():
    client = _client(Clock(), per_caller=1)
    client.get("/cart/t", headers={"Poppy-Session": "not-a-jwt"})

    assert client.get("/cart/t", headers={"Poppy-Session": "a.b!.c"}).status_code == 429


def test_the_trusted_proxy_header_names_the_caller():
    client = _client(Clock(), per_caller=1, client_ip_header="CF-Connecting-IP")
    client.get("/cart/t", headers={"CF-Connecting-IP": "203.0.113.1"})

    assert client.get("/cart/t", headers={"CF-Connecting-IP": "203.0.113.1"}).status_code == 429
    assert client.get("/cart/t", headers={"CF-Connecting-IP": "203.0.113.2"}).status_code == 200


def test_the_gateway_applies_its_configured_budget():
    settings = Settings(
        public_base_url="https://shop.example.com", id_secret=SECRET, rate_limit_per_minute=1
    )
    client = TestClient(create_app(settings))
    client.get("/.well-known/poppy.json")

    assert client.get("/.well-known/poppy.json").status_code == 429


def test_budgets_are_read_from_the_environment():
    settings = Settings.from_env(
        {
            "RATE_LIMIT_PER_MINUTE": "30",
            "CHAT_RATE_LIMIT_PER_MINUTE": "4",
            "CHAT_RATE_LIMIT_TOTAL_PER_MINUTE": "50",
            "CLIENT_IP_HEADER": " CF-Connecting-IP ",
        }
    )

    assert settings.rate_limit_per_minute == 30
    assert settings.chat_rate_limit_per_minute == 4
    assert settings.chat_rate_limit_total_per_minute == 50
    assert settings.client_ip_header == "CF-Connecting-IP"


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_budget_must_be_a_positive_whole_number(value):
    with pytest.raises(SettingsError, match="RATE_LIMIT_PER_MINUTE"):
        Settings.from_env({"RATE_LIMIT_PER_MINUTE": value})
