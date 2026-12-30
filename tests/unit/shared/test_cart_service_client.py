# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The store's cart service, as the assistant, the website and the agent gateway call it."""

from __future__ import annotations

from typing import Any

import requests
from shared.commerce_contracts import (
    AddCartItemsInput,
    CartItemRequest,
    CartLineRemoval,
    ChangeCartLineSizeInput,
    RemoveCartLinesInput,
)
from shared.commerce_tools import add_cart_items, change_cart_line_size, remove_cart_lines

URL = "http://memory-retriever:8011"
LINE = {"cart_line_id": "l1", "product_id": "dress", "item": "Dress", "amount": 2, "size": "M"}


class Response:
    def __init__(self, body: Any, status: int = 200) -> None:
        self.body, self.status_code = body, status

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class Session:
    def __init__(self, response: Response | None = None, exc: Exception | None = None) -> None:
        self.response, self.exc = response, exc
        self.calls: list[tuple[str, str, dict]] = []

    def _call(self, method: str, url: str, json: dict, timeout: float) -> Response:
        self.calls.append((method, url, json))
        if self.exc:
            raise self.exc
        return self.response

    def post(self, url: str, *, json: dict, timeout: float) -> Response:
        return self._call("post", url, json, timeout)

    def put(self, url: str, *, json: dict, timeout: float) -> Response:
        return self._call("put", url, json, timeout)


def _add(session: Session, *items: CartItemRequest):
    request = AddCartItemsInput(user_id="7", items=list(items), idempotency_key="k1")
    return add_cart_items(request, URL, session=session)


def _resize(session: Session, quantity: int | None = None):
    request = ChangeCartLineSizeInput(
        user_id="7", cart_line_id="l 1", size="L", quantity=quantity, idempotency_key="k1"
    )
    return change_cart_line_size(request, URL, session=session)


def test_an_add_sends_only_product_size_and_quantity() -> None:
    session = Session(Response({"cart_lines": [LINE]}))

    result = _add(session, CartItemRequest(product_id="dress", size="M", quantity=2))

    assert session.calls == [
        (
            "post",
            f"{URL}/user/7/cart/items",
            {
                "items": [{"product_id": "dress", "quantity": 2, "size": "M"}],
                "idempotency_key": "k1",
            },
        )
    ]
    assert result.ok
    assert [(li.cart_line_id, li.quantity, li.size) for li in result.lines] == [("l1", 2, "M")]


def test_a_refusal_lists_each_refused_item() -> None:
    refused = [{"index": 0, "product_id": "dress", "error": "size_not_sold", "sizes": ["S"]}]
    detail = {"error": "refused", "message": "Nothing was added.", "refused": refused}
    session = Session(Response({"detail": detail}, 422))

    result = _add(session, CartItemRequest(product_id="dress", size="XL"))

    assert not result.ok
    assert result.error.code == "refused"
    assert result.error.details == {"refused": refused}
    assert result.error.retryable is False


def test_no_catalog_answer_is_worth_retrying() -> None:
    detail = {"error": "catalog_unavailable", "message": "The catalog could not answer."}
    result = _add(Session(Response({"detail": detail}, 503)), CartItemRequest(product_id="x"))

    assert (result.error.code, result.error.retryable) == ("catalog_unavailable", True)


def test_a_reused_key_is_a_conflict() -> None:
    result = _add(Session(Response({"detail": "used"}, 409)), CartItemRequest(product_id="x"))

    assert result.error.code == "idempotency_conflict"


def test_an_unreachable_cart_is_worth_retrying() -> None:
    session = Session(exc=requests.ConnectionError("refused"))

    result = _add(session, CartItemRequest(product_id="x"))

    assert (result.error.code, result.error.retryable) == ("cart_update_failed", True)


def test_a_size_change_names_the_line_and_the_size() -> None:
    session = Session(Response({"cart_line": {**LINE, "size": "L"}}))

    result = _resize(session, quantity=2)

    assert session.calls == [
        (
            "put",
            f"{URL}/user/7/cart/l%201/size",
            {"size": "L", "quantity": 2, "idempotency_key": "k1"},
        )
    ]
    assert (result.ok, result.changed_line.size) == (True, "L")


def test_a_size_change_keeps_the_quantity_unless_given() -> None:
    session = Session(Response({"cart_line": LINE}))

    _resize(session)

    assert "quantity" not in session.calls[0][2]


def test_a_size_refusal_carries_the_sizes_sold() -> None:
    detail = {"error": "size_not_sold", "message": "Choose S or M.", "sizes": ["S", "M"]}

    result = _resize(Session(Response({"detail": detail}, 422)))

    assert (result.error.code, result.error.details) == ("size_not_sold", {"sizes": ["S", "M"]})


def test_a_size_change_of_a_missing_line_is_not_found() -> None:
    result = _resize(Session(Response({"detail": "Cart line not found"}, 404)))

    assert result.error.code == "cart_line_not_found"


def _remove(session: Session, *lines: CartLineRemoval):
    request = RemoveCartLinesInput(user_id="7", lines=list(lines), idempotency_key="k1")
    return remove_cart_lines(request, URL, session=session)


def test_a_remove_names_each_line_and_any_quantity() -> None:
    session = Session(Response({"cart_lines": [LINE], "message": "Removed 1 of 'Dress'"}))

    result = _remove(
        session, CartLineRemoval(cart_line_id="l1", quantity=1), CartLineRemoval(cart_line_id="l2")
    )

    assert session.calls == [
        (
            "post",
            f"{URL}/user/7/cart/items/remove",
            {
                "lines": [{"cart_line_id": "l1", "quantity": 1}, {"cart_line_id": "l2"}],
                "idempotency_key": "k1",
            },
        )
    ]
    assert (result.ok, result.message) == (True, "Removed 1 of 'Dress'")


def test_a_remove_of_a_missing_line_names_it() -> None:
    detail = {"error": "cart_line_not_found", "cart_line_ids": ["l2"]}
    session = Session(Response({"detail": detail}, status=404))

    result = _remove(
        session, CartLineRemoval(cart_line_id="l1"), CartLineRemoval(cart_line_id="l2")
    )

    assert not result.ok
    assert result.error.code == "cart_line_not_found"
    assert result.error.details == {"cart_line_ids": ["l2"]}

