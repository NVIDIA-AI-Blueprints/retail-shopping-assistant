# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import httpx
import pytest

from src.identity import TurnIds
from src.shop import Shop, ShopUnavailable

IDS = TurnIds(user_id=7, conversation_id="poppy-c", cart_id="poppy-k", request_id="poppy-r")

PRODUCT = {
    "product_id": "p-1",
    "display_name": "Black Midi Dress",
    "description": "long text",
    "category": "dresses",
    "brand": None,
    "price": {"amount": 49.5, "currency": "USD"},
    "image_url": "/images/Black_Midi_Dress.jpg",
    "availability": "unknown",
    "attributes": {"catalog_text": "internal"},
    "group": "Dresses",
}


def _sse(*chunks: dict, done: bool = True) -> str:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines)


def _shop(handler, **kwargs) -> tuple[Shop, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(record))
    return Shop(client, "http://orchestrator:8009", turn_timeout_s=5, **kwargs), seen


def _turn(shop: Shop, text: str = "a black dress"):
    return asyncio.run(shop.turn(IDS, text))


def _stream(*chunks: dict):
    return lambda _: httpx.Response(200, text=_sse(*chunks))


def test_request_carries_only_derived_handles_and_text():
    shop, seen = _shop(_stream({"type": "content", "payload": "Hi"}))
    _turn(shop, "find a jacket")

    assert str(seen[0].url) == "http://orchestrator:8009/query/stream"
    assert json.loads(seen[0].content) == {
        "user_id": 7,
        "query": "find a jacket",
        "conversation_id": "poppy-c",
        "cart_id": "poppy-k",
        "request_id": "poppy-r",
    }


def test_reply_collects_content_and_products():
    shop, _ = _shop(
        _stream(
            {"type": "progress", "payload": "Searching"},
            {"type": "products", "payload": [PRODUCT]},
            {"type": "images", "payload": {"Black Midi Dress": "/images/Black_Midi_Dress.jpg"}},
            {"type": "content", "payload": "Here is a dress."},
            {"type": "metrics", "payload": {"timings": {}}},
        )
    )

    reply = _turn(shop)

    assert reply.text == "Here is a dress."
    assert reply.products == [
        {
            "product_id": "p-1",
            "name": "Black Midi Dress",
            "category": "dresses",
            "group": "Dresses",
            "price": {"amount": 4950, "currency": "USD"},
        }
    ]


def test_relative_images_become_absolute_only_with_a_base_url():
    shop, _ = _shop(
        _stream({"type": "products", "payload": [PRODUCT]}),
        image_base_url="https://storefront.example.com/",
    )

    assert _turn(shop).products[0]["image_url"] == (
        "https://storefront.example.com/images/Black_Midi_Dress.jpg"
    )


def test_stream_error_is_unavailable_and_hides_the_internal_message(caplog):
    shop, _ = _shop(_stream({"type": "error", "payload": "Traceback: secret detail"}))

    with pytest.raises(ShopUnavailable) as raised:
        _turn(shop)

    assert "secret detail" not in str(raised.value)
    assert "secret detail" in caplog.text


@pytest.mark.parametrize("status", [400, 422, 500, 502])
def test_non_200_is_unavailable(status):
    shop, _ = _shop(lambda _: httpx.Response(status, json={"detail": "nope"}))

    with pytest.raises(ShopUnavailable, match=str(status)):
        _turn(shop)


def test_unreachable_orchestrator_is_unavailable():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    shop, _ = _shop(refuse)

    with pytest.raises(ShopUnavailable, match="unreachable"):
        _turn(shop)


def test_slow_turn_times_out():
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, text=_sse())

    client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    shop = Shop(client, "http://orchestrator:8009", turn_timeout_s=0.05)

    with pytest.raises(ShopUnavailable, match="timed out"):
        _turn(shop)


def test_unparseable_lines_are_skipped():
    shop, _ = _shop(
        lambda _: httpx.Response(
            200, text=": comment\n\ndata: not json\n\n" + _sse({"type": "content", "payload": "ok"})
        )
    )

    assert _turn(shop).text == "ok"
