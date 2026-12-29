# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import shlex

import httpx
import pytest
from fastapi.testclient import TestClient
from shared.commerce_contracts import GetCartResult

from src import trace
from src.main import create_app
from src.settings import Settings
from tests.fake_agent import CLIENT_ID, SECRET, STORE, FakeAgent
from tests.fake_store import FakeStore
from tests.test_api import Orchestrator, Shopper
from tests.test_mcp_cart import CART, DRESS, DRESS_M, SCARF, _poppy


async def _public(host: str) -> list[str]:
    return ["93.184.215.14"]


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())

    def last(self) -> dict[str, str]:
        return _fields(self.lines[-1])


def _fields(line: str) -> dict[str, str]:
    return dict(field.split("=", 1) for field in shlex.split(line))


@pytest.fixture
def lines():
    handler = Lines()
    trace.log.addHandler(handler)
    yield handler
    trace.log.removeHandler(handler)


@pytest.fixture
def agent() -> FakeAgent:
    return FakeAgent()


def _client(agent: FakeAgent, **settings) -> TestClient:
    settings = Settings(
        **{
            "public_base_url": STORE,
            "id_secret": SECRET,
            "allowed_agents": frozenset({CLIENT_ID}),
            **settings,
        }
    )
    app = create_app(
        settings,
        store=FakeStore(GetCartResult(ok=True, cart=CART), products=[DRESS, SCARF]),
        agent_http=httpx.AsyncClient(transport=agent.transport()),
        shop_http=httpx.AsyncClient(transport=Orchestrator().transport()),
        resolve=_public,
    )
    return TestClient(app)


def _tool(name: str, arguments: dict) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def test_discovery_is_traced(agent, lines):
    _client(agent).get("/.well-known/poppy.json")

    line = lines.last()
    assert (line["door"], line["action"], line["status"], line["outcome"]) == (
        "discovery",
        "GET",
        "200",
        "ok",
    )
    assert int(line["ms"]) >= 0


def test_a_signed_tool_call_names_the_agent_tool_and_hashed_shopper(agent, lines):
    arguments = {"idempotency_key": "k-secret-1", "items": [DRESS_M]}
    headers = _poppy(agent, sub="usr_Q7c1vK")
    _client(agent).post("/mcp", json=_tool("add_to_cart", arguments), headers=headers)

    line = lines.last()
    assert line["door"] == "mcp"
    assert line["action"] == "tools/call"
    assert line["tool"] == "add_to_cart"
    assert line["agent"] == CLIENT_ID
    assert line["shopper"] == trace.shopper("usr_Q7c1vK")
    assert line["outcome"] == "ok"
    assert '"idempotency_key":"***"' in line["args"]
    assert "k-secret-1" not in lines.lines[-1]
    assert "usr_Q7c1vK" not in lines.lines[-1]
    assert headers["Poppy-Session"] not in lines.lines[-1]


def test_an_unsigned_call_is_anonymous_and_a_tool_error_is_named(agent, lines):
    _client(agent).post("/mcp", json=_tool("add_to_cart", {"items": [DRESS_M]}))

    line = lines.last()
    assert (line["agent"], line["tool"], line["outcome"]) == (
        "anonymous",
        "add_to_cart",
        "invalid_arguments",
    )


def test_an_mcp_notification_is_traced_by_method(agent, lines):
    body = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    _client(agent).post("/mcp", json=body)

    line = lines.last()
    assert (line["action"], line["status"]) == ("notifications/initialized", "202")


def test_a_refused_agent_is_traced_with_its_unverified_name(lines):
    stranger = FakeAgent()
    client = _client(stranger, allowed_agents=frozenset({"https://other.example/agent.json"}))
    headers = _poppy(stranger)
    client.post("/mcp", json=_tool("get_cart", {}), headers=headers)

    line = lines.last()
    assert line["agent"] == f"{CLIENT_ID}(unverified)"
    assert line["outcome"] == "invalid_session"
    assert "shopper" not in line
    assert headers["Poppy-Session"] not in lines.lines[-1]


def test_a_conversation_is_traced_by_action_and_event_types(agent, lines):
    with _client(agent) as client:
        shopper = Shopper(client, agent)
        conversation_id = shopper.start(
            message={"author": {"type": "agent"}, "text": "a gown"}
        ).json()["conversation_id"]
        shopper.events(conversation_id)

    start = _fields(lines.lines[-2])
    assert (start["door"], start["action"], start["conversation"]) == (
        "conversation",
        "start",
        conversation_id,
    )
    assert "message" in start["events"].split(",")
    assert lines.last()["action"] == "events"
    assert all("gown" not in line for line in lines.lines)


def test_a_rate_limited_request_is_traced(agent, lines):
    client = _client(agent, rate_limit_per_minute=1)
    client.get("/.well-known/poppy.json")
    client.get("/.well-known/poppy.json")

    assert (lines.last()["status"], lines.last()["outcome"]) == ("429", "rate_limited")


def test_health_is_not_traced(agent, lines):
    _client(agent).get("/health")

    assert lines.lines == []


def test_long_arguments_are_cut():
    shown = trace.arguments({"query": "x" * 500})

    assert len(shown) == trace.MAX_ARGUMENTS_CHARS
    assert shown.endswith("…")
