# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from src.main import create_app
from src.settings import Settings
from tests.fake_agent import CLIENT_ID, SECRET, STORE, FakeAgent

ENDPOINT = "/poppy/conversations"
HI = {"author": {"type": "agent"}, "text": "a black dress"}
PRODUCT = {
    "product_id": "p-1",
    "display_name": "Black Midi Dress",
    "category": "dresses",
    "price": {"amount": 49.5, "currency": "USD"},
    "group": "Dresses",
}


async def _public(host: str) -> list[str]:
    return ["93.184.215.14"]


class Orchestrator:
    """Answers /query/stream with one product and the text it was asked."""

    def __init__(self, status: int = 200):
        self.status = status
        self.delay_s = 0.0
        self.queries: list[dict] = []

    def transport(self) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.queries.append(body)
            await asyncio.sleep(self.delay_s)
            chunks = [
                {"type": "products", "payload": [PRODUCT]},
                {"type": "content", "payload": f"You asked: {body['query']}"},
            ]
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(self.status, text=text)

        return httpx.MockTransport(handler)


class Shopper:
    """Signs each request as the fake personal agent would."""

    def __init__(self, client: TestClient, agent: FakeAgent, sub: str = "usr_Q7c1vK"):
        self.client, self.agent, self.sub = client, agent, sub

    def _headers(self, method: str, path: str) -> dict:
        token = self.agent.session_jwt(method, path, sub=self.sub)
        return {"Poppy-Session": token, "Poppy-Version": "1.0"}

    def post(self, path: str, body, query: str = "") -> httpx.Response:
        headers = self._headers("POST", path)
        if isinstance(body, dict):
            return self.client.post(path + query, json=body, headers=headers)
        return self.client.post(
            path + query, content=body, headers={**headers, "Content-Type": "application/json"}
        )

    def get(self, path: str, query: str = "") -> httpx.Response:
        return self.client.get(path + query, headers=self._headers("GET", path))

    def start(self, request_id: str = "r1", message: dict = HI, query: str = "?wait=5"):
        return self.post(ENDPOINT, {"id": request_id, "message": message}, query)

    def send(self, conversation_id: str, request_id: str, message: dict = HI, query: str = ""):
        path = f"{ENDPOINT}/{conversation_id}/messages"
        return self.post(path, {"id": request_id, "message": message}, query)

    def events(self, conversation_id: str, query: str = ""):
        return self.get(f"{ENDPOINT}/{conversation_id}/events", query)

    def until_idle(self, conversation_id: str, after: str | None = None) -> list[dict]:
        events, cursor = [], f"&cursor={after}" if after else ""
        while True:
            read = self.events(conversation_id, f"?wait=5{cursor}").json()
            events += read["events"]
            cursor = f"&cursor={read['cursor']}" if read["cursor"] else ""
            if not read["working"] and not read["has_more"]:
                return events


@pytest.fixture
def orchestrator() -> Orchestrator:
    return Orchestrator()


@pytest.fixture
def shopper(orchestrator):
    agent = FakeAgent()
    settings = Settings(
        public_base_url=STORE, allowed_agents=frozenset({CLIENT_ID}), id_secret=SECRET
    )
    app = create_app(
        settings,
        agent_http=httpx.AsyncClient(transport=agent.transport()),
        shop_http=httpx.AsyncClient(transport=orchestrator.transport()),
        resolve=_public,
    )
    with TestClient(app) as client:
        yield Shopper(client, agent)


def _replies(events: list[dict]) -> list[dict]:
    return [
        e["message"] for e in events if e["type"] == "message" and e["message"]["role"] == "company"
    ]


def test_start_with_wait_returns_the_reply_and_products(shopper, orchestrator):
    response = shopper.start()

    assert response.status_code == 201, response.text
    read = response.json()
    conversation_id = read["conversation_id"]
    assert read["events"][0]["message"] == {**HI, "id": "r1", "role": "user"}
    events = read["events"] + shopper.until_idle(conversation_id, read["cursor"])
    assert [e["id"] for e in events] == list(dict.fromkeys(e["id"] for e in events))
    (reply,) = _replies(events)
    assert reply["text"] == "You asked: a black dress"
    assert reply["as_of_request"] == "r1"
    assert reply["data"]["products"][0]["name"] == "Black Midi Dress"
    assert orchestrator.queries[0]["query"] == "a black dress"


def test_start_without_wait_returns_only_the_conversation_id(shopper):
    response = shopper.start(query="")

    assert response.status_code == 201
    assert list(response.json()) == ["conversation_id"]


def test_follow_up_goes_to_the_same_orchestrator_conversation(shopper, orchestrator):
    conversation_id = shopper.start().json()["conversation_id"]
    shopper.until_idle(conversation_id)

    response = shopper.send(conversation_id, "r2", {"author": {"type": "human"}, "text": "first"})

    assert response.status_code == 202
    assert response.json() == {"conversation_id": conversation_id}
    shopper.until_idle(conversation_id)
    first, second = orchestrator.queries
    assert first["conversation_id"] == second["conversation_id"]
    assert first["cart_id"] == second["cart_id"]
    assert first["request_id"] != second["request_id"]


def test_exact_retry_does_not_run_the_turn_again(shopper, orchestrator):
    first = shopper.start(query="").json()
    shopper.until_idle(first["conversation_id"])

    again = shopper.start(query="")

    assert again.status_code == 201
    assert again.json() == first
    assert len(orchestrator.queries) == 1


def test_reused_request_id_with_another_body_conflicts(shopper):
    shopper.start(query="")

    response = shopper.start(message={"author": {"type": "agent"}, "text": "other"}, query="")

    assert response.status_code == 409
    assert response.json() == {"error": "request_id_conflict"}


def test_another_shopper_cannot_read_the_conversation(shopper):
    conversation_id = shopper.start(query="").json()["conversation_id"]
    stranger = Shopper(shopper.client, shopper.agent, sub="usr_other")

    response = stranger.events(conversation_id)

    assert response.status_code == 404
    assert response.json() == {"error": "conversation_not_found"}


def test_context_only_message_is_recorded_but_not_sent(shopper, orchestrator):
    conversation_id = shopper.start().json()["conversation_id"]
    shopper.until_idle(conversation_id)

    context = {"author": {"type": "agent"}, "context": {"user_available": False}}
    assert shopper.send(conversation_id, "r2", context).status_code == 202

    events = shopper.until_idle(conversation_id)
    assert len(orchestrator.queries) == 1
    assert any(e["message"].get("context") == {"user_available": False} for e in events)


def test_data_is_sent_with_the_text(shopper, orchestrator):
    message = {"author": {"type": "agent"}, "text": "this one", "data": {"size": "M"}}
    shopper.until_idle(shopper.start(message=message).json()["conversation_id"])

    assert orchestrator.queries[0]["query"] == 'this one\n\nDetails: {"size": "M"}'


def test_orchestrator_failure_becomes_an_apology(shopper, orchestrator):
    orchestrator.status = 500
    conversation_id = shopper.start().json()["conversation_id"]

    (reply,) = _replies(shopper.until_idle(conversation_id))
    assert "unavailable" in reply["text"]
    assert "data" not in reply


def test_read_without_wait_has_every_field(shopper):
    conversation_id = shopper.start(query="").json()["conversation_id"]

    read = shopper.events(conversation_id).json()

    assert set(read) == {
        "conversation_id",
        "events",
        "cursor",
        "has_more",
        "working",
        "handoff",
        "responder",
        "closed",
    }


@pytest.mark.parametrize(
    "body, description",
    [
        (b"not json", "JSON"),
        (b"[]", "object"),
        ({"message": HI}, "id"),
        ({"id": "bad id!", "message": HI}, "id"),
        ({"id": "r1", "message": "hi"}, "message"),
        ({"id": "r1", "message": {"text": "hi"}}, "author"),
        ({"id": "r1", "message": {"author": {"type": "agent"}}}, "text, data"),
        ({"id": "r1", "message": {"author": {"type": "agent"}, "text": 3}}, "text"),
        ({"id": "r1", "message": {"author": {"type": "agent"}, "data": []}}, "data"),
        ({"id": "r1"}, "message"),
        ({"id": "r1", "parent_conversation_id": 3, "message": HI}, "parent_conversation_id"),
    ],
)
def test_malformed_start_is_invalid_request(shopper, body, description):
    if isinstance(body, dict):
        body = json.dumps(body).encode()

    response = shopper.post(ENDPOINT, body)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert description in response.json()["error_description"]


@pytest.mark.parametrize("query", ["?wait=-1", "?wait=1.5", "?wait=soon"])
def test_wait_must_be_whole_seconds(shopper, query):
    response = shopper.start(query=query)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


def test_unknown_cursor_is_invalid(shopper):
    conversation_id = shopper.start(query="").json()["conversation_id"]

    response = shopper.events(conversation_id, "?cursor=evt_unknown")

    assert response.status_code == 400
    assert response.json() == {"error": "invalid_cursor"}


def test_unknown_conversation_is_not_found(shopper):
    assert shopper.events("cnv_unknown").status_code == 404
    assert shopper.send("cnv_unknown", "r9").status_code == 404


def _ready(shopper: Shopper) -> str:
    conversation_id = shopper.start().json()["conversation_id"]
    shopper.until_idle(conversation_id)
    return conversation_id


def _action(shopper: Shopper, conversation_id: str, action: str, request_id: str, query=""):
    return shopper.post(f"{ENDPOINT}/{conversation_id}/{action}", {"id": request_id}, query)


def _cursor(shopper: Shopper, conversation_id: str) -> str:
    return shopper.events(conversation_id).json()["cursor"]


def test_handoff_finds_no_one_and_says_so(shopper):
    conversation_id = _ready(shopper)
    cursor = _cursor(shopper, conversation_id)

    response = _action(shopper, conversation_id, "handoff", "h1")

    assert response.status_code == 202
    assert response.json() == {"conversation_id": conversation_id}
    events = shopper.until_idle(conversation_id, cursor)
    states = [(e["handoff"], e["responder"]) for e in events if e["type"] == "state"]
    assert states == [("pending", "agent"), ("none", "agent")]
    (reply,) = _replies(events)
    assert "No one from the store is available" in reply["text"]
    assert reply["as_of_request"] == "h1"
    read = shopper.events(conversation_id).json()
    assert (read["handoff"], read["responder"], read["working"]) == ("none", "agent", False)


def test_handoff_cancel_changes_nothing(shopper):
    conversation_id = _ready(shopper)
    cursor = _cursor(shopper, conversation_id)

    assert _action(shopper, conversation_id, "handoff/cancel", "x1").status_code == 202

    read = shopper.events(conversation_id, f"?cursor={cursor}").json()
    while read["working"]:
        read = shopper.events(conversation_id, f"?cursor={cursor}").json()
    assert read["events"] == []


def test_close_ends_the_conversation(shopper):
    conversation_id = _ready(shopper)

    response = _action(shopper, conversation_id, "close", "c1", "?wait=5")

    assert response.status_code == 202
    read = response.json()
    assert read["closed"] is True and read["working"] is False
    assert read["events"][-1]["type"] == "state" and read["events"][-1]["closed"] is True
    for action in ("handoff", "handoff/cancel"):
        refused = _action(shopper, conversation_id, action, f"after-{action.replace('/', '-')}")
        assert refused.status_code == 409
        assert refused.json() == {"error": "conversation_closed"}
    refused = shopper.send(conversation_id, "after-message")
    assert refused.json() == {"error": "conversation_closed"}
    assert _action(shopper, conversation_id, "close", "c2").status_code == 202
    assert _action(shopper, conversation_id, "close", "c1").status_code == 202
    assert len(shopper.events(conversation_id).json()["events"]) == len(read["events"])


def test_close_drops_a_message_not_yet_answered(shopper, orchestrator):
    orchestrator.delay_s = 0.3
    conversation_id = shopper.start(query="").json()["conversation_id"]

    _action(shopper, conversation_id, "close", "c1")
    time.sleep(0.5)

    events = shopper.events(conversation_id).json()["events"]
    assert len(orchestrator.queries) == 1
    assert _replies(events) == []
    assert events[-1]["type"] == "state" and events[-1]["closed"] is True


@pytest.mark.parametrize("action", ["handoff", "handoff/cancel", "close"])
def test_actions_need_a_request_id(shopper, action):
    conversation_id = _ready(shopper)

    response = shopper.post(f"{ENDPOINT}/{conversation_id}/{action}", {})

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


@pytest.mark.parametrize("action", ["handoff", "handoff/cancel", "close"])
def test_actions_on_an_unknown_conversation_are_not_found(shopper, action):
    response = _action(shopper, "cnv_unknown", action, "a1")

    assert response.status_code == 404
    assert response.json() == {"error": "conversation_not_found"}


def test_routes_need_a_session(shopper):
    response = shopper.client.post(ENDPOINT, json={"id": "r1", "message": HI})

    assert response.status_code == 400
    assert response.json()["error"] in {"invalid_session", "version_unsupported"}


HUMAN = {"author": {"type": "human"}, "text": "Is the black dress true to size?"}


def _direct(shopper: Shopper, parent_id: str, request_id: str = "d1", **extra):
    body = {"id": request_id, "parent_conversation_id": parent_id, "message": HUMAN, **extra}
    return shopper.post(ENDPOINT, body)


def test_a_direct_conversation_continues_the_parents_history(shopper, orchestrator):
    parent_id = _ready(shopper)

    response = _direct(shopper, parent_id)

    assert response.status_code == 201
    direct_id = response.json()["conversation_id"]
    assert direct_id != parent_id
    assert _replies(shopper.until_idle(direct_id))[-1]["text"].startswith("You asked: Is the")
    first, direct = orchestrator.queries
    assert direct["conversation_id"] == first["conversation_id"]
    opened = [e for e in shopper.events(parent_id).json()["events"] if e["type"] == "direct_opened"]
    assert [e["conversation_id"] for e in opened] == [direct_id]


def test_the_parent_takes_no_messages_while_a_direct_conversation_is_open(shopper):
    parent_id = _ready(shopper)
    direct_id = _direct(shopper, parent_id).json()["conversation_id"]

    for response in (
        shopper.send(parent_id, "r2"),
        _action(shopper, parent_id, "handoff", "r3"),
        _action(shopper, parent_id, "handoff/cancel", "r4"),
        _direct(shopper, parent_id, "d2"),
    ):
        assert response.status_code == 409
        assert response.json() == {
            "error": "direct_conversation_open",
            "conversation_id": direct_id,
        }
    assert shopper.events(parent_id).status_code == 200


def test_closing_the_direct_conversation_frees_the_parent(shopper):
    parent_id = _ready(shopper)
    direct_id = _direct(shopper, parent_id).json()["conversation_id"]
    shopper.until_idle(direct_id)

    _action(shopper, direct_id, "close", "c1")

    closed = [e for e in shopper.events(parent_id).json()["events"] if e["type"] == "direct_closed"]
    assert [e["conversation_id"] for e in closed] == [direct_id]
    assert shopper.send(parent_id, "r2").status_code == 202
    assert _direct(shopper, parent_id, "d2").status_code == 201


def test_closing_the_parent_closes_its_direct_conversation(shopper):
    parent_id = _ready(shopper)
    direct_id = _direct(shopper, parent_id).json()["conversation_id"]

    _action(shopper, parent_id, "close", "c1")

    assert shopper.events(direct_id).json()["closed"] is True


def test_a_direct_conversation_retried_is_the_same_one(shopper):
    parent_id = _ready(shopper)
    first = _direct(shopper, parent_id).json()["conversation_id"]

    assert _direct(shopper, parent_id).json()["conversation_id"] == first


@pytest.mark.parametrize(
    "parent, status, error",
    [
        ("unknown", 404, "conversation_not_found"),
        ("other_owner", 404, "conversation_not_found"),
        ("closed", 409, "conversation_closed"),
        ("direct", 400, "invalid_request"),
    ],
)
def test_a_direct_conversation_needs_an_open_parent_of_the_owner(shopper, parent, status, error):
    parent_id = _ready(shopper)
    if parent == "unknown":
        parent_id = "cnv_unknown"
    elif parent == "other_owner":
        shopper = Shopper(shopper.client, shopper.agent, sub="usr_other")
    elif parent == "closed":
        _action(shopper, parent_id, "close", "c1")
    elif parent == "direct":
        parent_id = _direct(shopper, parent_id).json()["conversation_id"]

    response = _direct(shopper, parent_id, "d9")

    assert response.status_code == status
    assert response.json()["error"] == error


def test_the_store_never_asks_for_the_shopper_so_an_acceptance_names_no_event(shopper):
    parent_id = _ready(shopper)
    body = {"id": "d1", "parent_conversation_id": parent_id, "user_requested_event_id": "evt_1"}

    response = shopper.post(ENDPOINT, body)
    unknown = shopper.post(ENDPOINT, {**body, "parent_conversation_id": "cnv_unknown"})

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert unknown.status_code == 404
    assert shopper.send(parent_id, "r2").status_code == 202
