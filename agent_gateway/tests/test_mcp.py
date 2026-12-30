# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi.testclient import TestClient
from shared.commerce_contracts import CommerceError, Money, ProductDetail, SearchCatalogResult

from src.main import create_app
from src.settings import Settings
from tests.fake_agent import SECRET, STORE
from tests.fake_store import FakeStore

DRESS = ProductDetail(
    product_id="p-1",
    display_name="Black Midi Dress",
    description="A dress for evenings.",
    category="dresses",
    price=Money(amount=49.5),
    image_url="/images/p-1.jpg",
    attributes={"sizes": ["S", "M", "L"]},
)


@pytest.fixture
def store() -> FakeStore:
    return FakeStore(products=[DRESS])


@pytest.fixture
def client(store) -> TestClient:
    settings = Settings(public_base_url=STORE, id_secret=SECRET, image_base_url=STORE)
    return TestClient(create_app(settings, store=store))


def _rpc(client: TestClient, method: str, params: dict | None = None, **headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return client.post("/mcp", json=body, headers=headers)


def _call(client: TestClient, name: str, arguments: dict) -> dict:
    response = _rpc(client, "tools/call", {"name": name, "arguments": arguments})
    assert response.status_code == 200
    return response.json()["result"]


@pytest.mark.parametrize(
    ("asked", "served"), [("2025-06-18", "2025-06-18"), ("1999-01-01", "2025-11-25")]
)
def test_initialize_agrees_a_version_and_offers_tools(client, asked, served):
    result = _rpc(client, "initialize", {"protocolVersion": asked}).json()["result"]

    assert result["protocolVersion"] == served
    assert result["capabilities"] == {"tools": {}}
    assert result["instructions"]


def test_catalog_tools_are_listed_as_reads(client):
    tools = _rpc(client, "tools/list").json()["result"]["tools"]

    assert [t["name"] for t in tools][:2] == ["search_products", "get_product"]
    assert all(t["annotations"]["readOnlyHint"] for t in tools[:2])
    assert tools[0]["inputSchema"]["required"] == ["query"]


def test_search_shows_products_in_the_agent_shape(client, store):
    result = _call(client, "search_products", {"query": "black dress", "limit": 3})

    assert result["isError"] is False
    assert result["structuredContent"]["products"] == [
        {
            "product_id": "p-1",
            "name": "Black Midi Dress",
            "category": "dresses",
            "price": {"amount": 4950, "currency": "USD"},
            "image_url": f"{STORE}/images/p-1.jpg",
            "sizes": ["S", "M", "L"],
        }
    ]
    assert (store.searches[0].query, store.searches[0].top_k) == ("black dress", 3)


def test_a_product_comes_with_its_description(client):
    product = _call(client, "get_product", {"product_id": "p-1"})["structuredContent"]["product"]

    assert product["description"] == "A dress for evenings."


def test_a_store_error_reaches_the_agent_without_internals(client, store):
    store.search = lambda _: SearchCatalogResult(
        ok=False,
        error=CommerceError(
            code="catalog_request_failed",
            message="Catalog search request failed.",
            details={"error": "http://catalog-retriever:8010 refused"},
        ),
    )

    result = _call(client, "search_products", {"query": "dress"})

    assert result["isError"] is True
    assert result["structuredContent"] == {
        "error": "catalog_request_failed",
        "message": "Catalog search request failed.",
    }


@pytest.mark.parametrize(
    "arguments", [{}, {"query": ""}, {"query": "dress", "limit": 99}, {"query": "x", "cart": 1}]
)
def test_bad_arguments_are_a_tool_error_the_agent_can_fix(client, arguments):
    result = _call(client, "search_products", arguments)

    assert result["isError"] is True
    assert result["structuredContent"]["error"] == "invalid_arguments"


def test_an_unknown_product_is_a_tool_error(client):
    result = _call(client, "get_product", {"product_id": "nope"})

    assert result["isError"] is True
    assert result["structuredContent"]["error"] == "product_not_found"


def test_protocol_errors_follow_json_rpc(client):
    assert _rpc(client, "resources/list").json()["error"]["code"] == -32601
    assert _rpc(client, "tools/call", {"name": "nope"}).json()["error"]["code"] == -32602
    bad = client.post("/mcp", content=b"{", headers={"Content-Type": "application/json"})
    assert (bad.status_code, bad.json()["error"]["code"]) == (400, -32700)


def test_notifications_are_accepted_without_an_answer(client):
    body = {"jsonrpc": "2.0", "method": "notifications/initialized"}

    response = client.post("/mcp", json=body)

    assert (response.status_code, response.content) == (202, b"")


def test_there_is_no_server_stream(client):
    assert client.get("/mcp").status_code == 405


def test_a_page_on_another_site_is_refused(client):
    assert _rpc(client, "ping", Origin="https://evil.example").status_code == 403
    assert _rpc(client, "ping", Origin=STORE).json()["result"] == {}
