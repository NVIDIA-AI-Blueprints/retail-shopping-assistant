# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The assistant's and the website's cart changes go to the store's cart service."""

from typing import Any

from orchestrator.src.cart_service import CartService, Item

URL = "http://memory-retriever:8011"
LINE = {"cart_line_id": "l1", "product_id": "p-1", "item": "Tee", "amount": 2, "size": "M"}


class Response:
    status_code = 200

    def __init__(self, body: Any) -> None:
        self.body = body

    def json(self) -> Any:
        return self.body

    def raise_for_status(self) -> None:
        pass


class Session:
    def __init__(self, body: Any) -> None:
        self.body = body
        self.calls: list[tuple[str, str, dict]] = []

    def post(self, url: str, *, json: dict, timeout: float) -> Response:
        self.calls.append(("post", url, json))
        return Response(self.body)

    def put(self, url: str, *, json: dict, timeout: float) -> Response:
        self.calls.append(("put", url, json))
        return Response(self.body)


def test_an_add_names_the_cart_and_sends_no_name_or_price():
    session = Session({"cart_lines": [LINE]})

    result = CartService(URL, session=session).add(
        42, [Item("p-1", 2, "M"), Item("p-2")], idempotency_key="k1"
    )

    assert session.calls == [
        (
            "post",
            f"{URL}/user/42/cart/items",
            {
                "items": [
                    {"product_id": "p-1", "quantity": 2, "size": "M"},
                    {"product_id": "p-2", "quantity": 1},
                ],
                "idempotency_key": "k1",
            },
        )
    ]
    assert [line.cart_line_id for line in result.lines] == ["l1"]


def test_a_size_change_is_one_call():
    session = Session({"cart_line": {**LINE, "size": "L"}})

    result = CartService(URL, session=session).change_size(
        42, cart_line_id="l1", quantity=2, size="L", idempotency_key="k1"
    )

    assert session.calls == [
        (
            "put",
            f"{URL}/user/42/cart/l1/size",
            {"size": "L", "quantity": 2, "idempotency_key": "k1"},
        )
    ]
    assert result.changed_line.size == "L"


def test_a_quantity_is_set_on_the_line():
    session = Session({"cart_line": {**LINE, "amount": 3}})

    result = CartService(URL, session=session).set_quantity(
        42, cart_line_id="l1", quantity=3, idempotency_key="k1"
    )

    assert session.calls == [
        ("put", f"{URL}/user/42/cart/l1/quantity", {"quantity": 3, "idempotency_key": "k1"})
    ]
    assert result.ok
