# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import time
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient
from shared.commerce_contracts import Cart, CartLine, GetCartResult, Money, ProductDetail

from src.identity import Identities
from src.main import create_app
from src.settings import Settings
from tests.fake_agent import CLIENT_ID, SECRET, STORE, FakeAgent
from tests.fake_store import FakeStore

DRESS = ProductDetail(
    product_id="p-1",
    display_name="Black Midi Dress",
    price=Money(amount=49.5),
    attributes={"sizes": ["S", "M", "L"]},
)
SCARF = ProductDetail(
    product_id="p-2",
    display_name="Silk Scarf",
    price=Money(amount=20),
    attributes={"sizes": ["onesize"]},
)
DRESS_M = {"product_id": "p-1", "size": "M"}
CART = Cart(
    user_id="1",
    lines=[
        CartLine(
            cart_line_id="l1",
            product_id="p-1",
            display_name="Black Midi Dress",
            quantity=2,
            size="M",
            unit_price=Money(amount=49.5),
        ),
        CartLine(cart_line_id="l2", product_id="p-2", display_name="Silk Scarf", quantity=1),
    ],
    subtotal=Money(amount=119.0),
)


async def _public(host: str) -> list[str]:
    return ["93.184.215.14"]


@pytest.fixture
def store() -> FakeStore:
    return FakeStore(GetCartResult(ok=True, cart=CART), products=[DRESS, SCARF])


@pytest.fixture
def agent() -> FakeAgent:
    return FakeAgent()


@pytest.fixture
def client(store, agent) -> TestClient:
    settings = Settings(
        public_base_url=STORE, id_secret=SECRET, allowed_agents=frozenset({CLIENT_ID})
    )
    app = create_app(
        settings,
        store=store,
        agent_http=httpx.AsyncClient(transport=agent.transport()),
        resolve=_public,
    )
    return TestClient(app)


_keys = itertools.count(1)
CHANGES = {"add_to_cart", "update_cart_item"}


def _call(client: TestClient, name: str, arguments: dict, headers: dict | None = None):
    """Calls a tool as a well-behaved agent does: a new key for each cart change."""
    if name in CHANGES:
        arguments = {"idempotency_key": f"test-change-{next(_keys):06d}", **arguments}
    return _raw_call(client, name, arguments, headers)


def _raw_call(client: TestClient, name: str, arguments: dict, headers: dict | None = None):
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    return client.post("/mcp", json=body, headers=headers or {})


def _result(client: TestClient, name: str, arguments: dict, headers: dict | None = None):
    result = _call(client, name, arguments, headers).json()["result"]
    return result["isError"], result["structuredContent"]


def _poppy(agent: FakeAgent, sub: str = "usr_Q7c1vK") -> dict:
    return {"Poppy-Session": agent.session_jwt("POST", "/mcp", sub=sub), "Poppy-Version": "1.0"}


def test_the_first_add_issues_a_cart_token_that_later_calls_reuse(client, store):
    is_error, added = _result(client, "add_to_cart", {"items": [DRESS_M]})

    assert not is_error
    assert added["cart_lines"][0] == {
        "cart_line_id": "l-p-1",
        "product_id": "p-1",
        "name": "Black Midi Dress",
        "quantity": 1,
        "size": "M",
        "unit_price": {"amount": 4950, "currency": "USD"},
    }
    token = added["cart_token"]
    _, again = _result(client, "add_to_cart", {"items": [DRESS_M], "cart_token": token})
    _, cart = _result(client, "get_cart", {"cart_token": token})

    key = Identities(SECRET).token_cart(token)
    assert again["cart_token"] == token
    assert [a.user_id for a in store.adds] == [str(key), str(key)]
    assert store.carts_read == [key]
    assert cart["cart"]["subtotal"] == {"amount": 11900, "currency": "USD"}
    assert cart["cart"]["lines"][0]["quantity"] == 2


def test_each_add_without_a_token_starts_its_own_cart(client, store):
    _, first = _result(client, "add_to_cart", {"items": [DRESS_M]})
    _, second = _result(client, "add_to_cart", {"items": [DRESS_M]})

    assert first["cart_token"] != second["cart_token"]
    assert store.adds[0].user_id != store.adds[1].user_id


def test_a_retried_first_add_reaches_the_same_cart(client, store):
    first_add = {"items": [DRESS_M], "idempotency_key": "6f1c2e0a-91d4-4b7e-a3c5-0d2f8b9e7a61"}
    _, first = _result(client, "add_to_cart", first_add)
    _, retry = _result(client, "add_to_cart", first_add)

    assert retry["cart_token"] == first["cart_token"]
    assert store.adds[0].user_id == store.adds[1].user_id
    assert store.adds[0].idempotency_key == store.adds[1].idempotency_key


def test_a_first_add_with_a_short_key_is_refused_before_any_write(client, store):
    is_error, body = _result(
        client, "add_to_cart", {"items": [DRESS_M], "idempotency_key": "same-change"}
    )

    assert (is_error, body["error"]) == (True, "invalid_arguments")
    assert "16" in body["message"]
    assert store.adds == []


def test_a_short_key_still_works_with_a_cart_token(client, store):
    token = _token(client)

    is_error, _ = _result(
        client, "add_to_cart", {"items": [DRESS_M], "cart_token": token, "idempotency_key": "k"}
    )

    assert not is_error
    assert store.adds[-1].idempotency_key == "k"


def test_a_cart_read_without_a_token_is_empty(client, store):
    assert _result(client, "get_cart", {}) == (False, {"cart": {"lines": []}})
    assert store.carts_read == []


@pytest.mark.parametrize("token", ["short", "x" * 43 + "!", "a" * 44])
def test_a_malformed_token_is_refused(client, token):
    is_error, body = _result(client, "get_cart", {"cart_token": token})

    assert is_error
    assert body["error"] in {"invalid_cart_token", "invalid_arguments"}


def test_changing_a_line_needs_a_cart(client, store):
    is_error, body = _result(client, "update_cart_item", {"cart_line_id": "l1", "quantity": 3})

    assert (is_error, body["error"]) == (True, "cart_token_required")
    assert store.updates == []


def test_quantity_zero_removes_the_line(client, store):
    _, added = _result(client, "add_to_cart", {"items": [DRESS_M]})
    token = added["cart_token"]

    _, set_three = _result(
        client, "update_cart_item", {"cart_line_id": "l1", "quantity": 3, "cart_token": token}
    )
    _, removed = _result(
        client, "update_cart_item", {"cart_line_id": "l1", "quantity": 0, "cart_token": token}
    )

    assert (set_three["removed"], set_three["cart_line"]["quantity"]) == (False, 3)
    assert removed == {"removed": True, "cart_token": token}


def _token(client: TestClient) -> str:
    return _result(client, "add_to_cart", {"items": [DRESS_M]})[1]["cart_token"]


def test_a_new_size_moves_the_line_in_one_call(client, store):
    token = _token(client)

    is_error, body = _result(
        client,
        "update_cart_item",
        {
            "cart_line_id": "l1",
            "quantity": 2,
            "size": "L",
            "cart_token": token,
            "idempotency_key": "k",
        },
    )

    assert not is_error
    assert body["cart_line"]["size"] == "L"
    assert body["replaced_cart_line_id"] == "l1"
    [resize] = store.resizes
    assert (resize.cart_line_id, resize.size, resize.quantity, resize.idempotency_key) == (
        "l1",
        "L",
        2,
        "k",
    )
    assert store.updates == []


def test_the_size_already_held_is_a_quantity_change(client, store):
    token = _token(client)

    _, body = _result(
        client,
        "update_cart_item",
        {"cart_line_id": "l1", "quantity": 3, "size": "m", "cart_token": token},
    )

    assert body["cart_line"]["quantity"] == 3
    assert "replaced_cart_line_id" not in body


def test_a_size_change_needs_a_line_this_cart_holds(client, store):
    token = _token(client)

    is_error, body = _result(
        client,
        "update_cart_item",
        {"cart_line_id": "nope", "quantity": 1, "size": "L", "cart_token": token},
    )

    assert (is_error, body["error"]) == (True, "cart_line_not_found")
    assert store.updates == []


def test_a_one_size_line_cannot_change_size(client, store):
    token = _token(client)

    is_error, body = _result(
        client,
        "update_cart_item",
        {"cart_line_id": "l2", "quantity": 1, "size": "L", "cart_token": token},
    )

    assert (is_error, body["error"]) == (True, "no_other_size")
    assert store.updates == []


def test_several_items_are_added_in_one_call(client, store):
    is_error, added = _result(
        client, "add_to_cart", {"items": [DRESS_M, {"product_id": "p-2", "quantity": 2}]}
    )

    assert not is_error
    assert [(li["product_id"], li["quantity"]) for li in added["cart_lines"]] == [
        ("p-1", 1),
        ("p-2", 2),
    ]
    assert len(store.adds) == 1


def test_one_refused_item_means_nothing_is_added(client, store):
    store.products["p-3"] = DRESS.model_copy(
        update={"product_id": "p-3", "display_name": "Red Coat", "availability": "out_of_stock"}
    )

    is_error, body = _result(
        client,
        "add_to_cart",
        {
            "items": [
                {"product_id": "p-2"},
                {"product_id": "p-1", "size": "XL"},
                {"product_id": "p-3", "size": "M"},
                {"product_id": "p-9"},
            ]
        },
    )

    assert (is_error, body["error"]) == (True, "size_not_sold")
    assert body["message"].startswith("Nothing was added.")
    assert [(r["index"], r["error"]) for r in body["details"]["refused"]] == [
        (1, "size_not_sold"),
        (2, "out_of_stock"),
        (3, "product_not_found"),
    ]
    assert body["details"]["refused"][0]["sizes"] == ["S", "M", "L"]
    assert store.adds == []


def test_a_cart_that_cannot_answer_says_so(client, store):
    store.fail_add = True

    is_error, body = _result(client, "add_to_cart", {"items": [DRESS_M, {"product_id": "p-2"}]})

    assert (is_error, body["error"]) == (True, "cart_update_failed")
    assert "details" not in body


def test_a_retry_key_reaches_the_cart(client, store):
    key = "retry-0001-0002-0003"
    _result(client, "add_to_cart", {"items": [DRESS_M], "idempotency_key": key})

    assert store.adds[0].idempotency_key == key


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("add_to_cart", {"items": [DRESS_M]}),
        ("update_cart_item", {"cart_line_id": "l1", "quantity": 2, "cart_token": "t"}),
    ],
)
def test_a_cart_change_without_a_key_is_refused(client, store, name, arguments):
    """Without a key a retry cannot be told from a second change, so neither is guessed."""

    result = _raw_call(client, name, arguments).json()["result"]

    assert result["isError"] is True
    assert result["structuredContent"]["error"] == "invalid_arguments"
    assert "idempotency_key" in result["structuredContent"]["message"]
    assert store.adds == []


def test_a_poppy_shopper_uses_the_cart_their_chat_uses(client, store, agent):
    headers = _poppy(agent)

    _, added = _result(client, "add_to_cart", {"items": [DRESS_M]}, headers)
    _, cart = _result(client, "get_cart", {}, _poppy(agent))

    key = Identities(SECRET).poppy_cart((CLIENT_ID, "usr_Q7c1vK"))
    assert "cart_token" not in added and "cart_token" not in cart
    assert store.adds[0].user_id == str(key)
    assert store.carts_read == [key]


def test_a_poppy_shopper_ignores_a_cart_token(client, store, agent):
    _, added = _result(client, "add_to_cart", {"items": [DRESS_M]})

    _result(client, "get_cart", {"cart_token": added["cart_token"]}, _poppy(agent))

    assert store.carts_read == [Identities(SECRET).poppy_cart((CLIENT_ID, "usr_Q7c1vK"))]


def test_two_poppy_shoppers_have_two_carts(client, store, agent):
    _result(client, "add_to_cart", {"items": [DRESS_M]}, _poppy(agent, "usr_a"))
    _result(client, "add_to_cart", {"items": [DRESS_M]}, _poppy(agent, "usr_b"))

    assert store.adds[0].user_id != store.adds[1].user_id


def test_a_bad_poppy_session_is_refused_not_ignored(client, store, agent):
    headers = {
        "Poppy-Session": agent.session_jwt("POST", "/poppy/conversations"),
        "Poppy-Version": "1.0",
    }

    response = _call(client, "add_to_cart", {"items": [DRESS_M]}, headers)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_session"
    assert store.adds == []


def test_the_checkout_link_opens_the_agent_built_cart(client, store):
    _, added = _result(client, "add_to_cart", {"items": [DRESS_M]})

    _, link = _result(client, "create_checkout_link", {"cart_token": added["cart_token"]})
    page = client.get(link["url"].removeprefix(STORE))

    assert link["url"].startswith(f"{STORE}/cart/")
    assert page.status_code == 200
    assert "Black Midi Dress (size M)" in page.text
    assert store.carts_read == [Identities(SECRET).token_cart(added["cart_token"])]


def test_the_checkout_link_says_when_it_expires(client):
    _, added = _result(client, "add_to_cart", {"items": [DRESS_M]})

    _, link = _result(client, "create_checkout_link", {"cart_token": added["cart_token"]})

    expires = int(link["url"].rsplit("/", 1)[1].split(".")[1])
    assert link["expires_at"].endswith("Z")
    assert datetime.fromisoformat(link["expires_at"]) == datetime.fromtimestamp(expires, UTC)
    assert expires - time.time() == pytest.approx(Settings().checkout_link_ttl_s, abs=5)


def test_a_checkout_link_needs_a_cart(client):
    is_error, body = _result(client, "create_checkout_link", {})

    assert (is_error, body["error"]) == (True, "cart_token_required")


def test_cart_changes_are_marked_as_writes(client):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    tools = {t["name"]: t for t in client.post("/mcp", json=body).json()["result"]["tools"]}

    assert tools["get_cart"]["annotations"]["readOnlyHint"] is True
    assert tools["add_to_cart"]["annotations"]["readOnlyHint"] is False
    assert tools["update_cart_item"]["annotations"]["destructiveHint"] is True
