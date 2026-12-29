# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cart takes a product, a size and a quantity; the catalog decides the rest.

Every caller, the store's website, its assistant or a shopper's own agent,
reaches these rules, so swapping one agent for another cannot change what a
cart may hold.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count

import pytest
from fastapi.testclient import TestClient
from memory_retriever.src import catalog_check
from memory_retriever.src import main as memory_main
from shared.commerce_contracts import CommerceError, Money, ProductDetail, ProductVariant
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

USER = 7
_keys = count()


def _product(product_id: str, name: str, sizes: list[str] | None, **fields) -> ProductDetail:
    attributes = {"sizes": sizes} if sizes is not None else {}
    price = fields.pop("price", 49.9)
    return ProductDetail(
        product_id=product_id,
        display_name=name,
        price=Money(amount=price) if price is not None else None,
        attributes=attributes,
        **fields,
    )


CATALOG = {
    "dress": _product("dress", "Black Satin Dress", ["S", "M", "L"]),
    "scarf": _product("scarf", "Silk Scarf", ["onesize"], price=19.0),
    "gone": _product("gone", "Sold Out Tee", ["M"], availability="out_of_stock"),
    "free": _product("free", "Priceless Hat", None, price=None),
    "boot": _product(
        "boot",
        "Hiking Boot",
        ["8", "9"],
        variants=[
            ProductVariant(
                variant_id="boot-9",
                product_id="boot",
                display_name="Hiking Boot 9",
                options={"size": "9"},
                availability="out_of_stock",
            )
        ],
    ),
}


def _from_catalog(product_id: str):
    if product_id == "down":
        raise catalog_check.CatalogUnavailable("timed out")
    found = CATALOG.get(product_id)
    if found is None:
        return CommerceError(code="product_not_found", message=f"No product '{product_id}'.")
    return found


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    monkeypatch.setattr(memory_main, "engine", engine)
    monkeypatch.setattr(memory_main, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(catalog_check, "product", _from_catalog)
    memory_main.Base.metadata.create_all(bind=engine)
    yield TestClient(memory_main.app)
    engine.dispose()


def _add(client: TestClient, *items: dict, key: str | None = None):
    body = {"items": list(items), "idempotency_key": key or f"k-{next(_keys)}"}
    return client.post(f"/user/{USER}/cart/items", json=body)


def _resize(client: TestClient, line_id: str, size: str, key: str | None = None, **extra):
    body = {"size": size, "idempotency_key": key or f"k-{next(_keys)}", **extra}
    return client.put(f"/user/{USER}/cart/{line_id}/size", json=body)


def _cart(client: TestClient) -> list[dict]:
    return client.get(f"/user/{USER}/cart").json()["cart"]


class TestAdd:
    def test_name_and_price_come_from_the_catalog(self, client) -> None:
        response = _add(client, {"product_id": "dress", "size": "m", "quantity": 2})

        assert response.status_code == 200
        [line] = _cart(client)
        assert (line["item"], line["price"], line["size"], line["amount"]) == (
            "Black Satin Dress",
            49.9,
            "M",
            2,
        )

    def test_several_items_are_added_in_one_call(self, client) -> None:
        response = _add(client, {"product_id": "dress", "size": "S"}, {"product_id": "scarf"})

        assert response.status_code == 200
        assert len(response.json()["cart_lines"]) == 2
        assert {line["product_id"] for line in _cart(client)} == {"dress", "scarf"}

    def test_the_same_product_and_size_adds_to_its_line(self, client) -> None:
        _add(client, {"product_id": "dress", "size": "S"})
        _add(client, {"product_id": "dress", "size": "S", "quantity": 2})

        [line] = _cart(client)
        assert line["amount"] == 3

    def test_a_size_for_a_one_size_product_is_dropped(self, client) -> None:
        _add(client, {"product_id": "scarf", "size": "M"})

        [line] = _cart(client)
        assert "size" not in line

    @pytest.mark.parametrize(
        ("item", "code"),
        [
            ({"product_id": "dress"}, "size_required"),
            ({"product_id": "dress", "size": "XL"}, "size_not_sold"),
            ({"product_id": "gone", "size": "M"}, "out_of_stock"),
            ({"product_id": "boot", "size": "9"}, "out_of_stock"),
            ({"product_id": "free"}, "price_unavailable"),
            ({"product_id": "nope"}, "product_not_found"),
        ],
    )
    def test_one_refused_item_adds_nothing(self, client, item, code) -> None:
        response = _add(client, {"product_id": "scarf"}, item)

        assert response.status_code == 422
        [refused] = response.json()["detail"]["refused"]
        assert (refused["index"], refused["error"]) == (1, code)
        assert _cart(client) == []

    def test_a_refused_size_lists_the_sizes_sold(self, client) -> None:
        response = _add(client, {"product_id": "dress", "size": "XL"})

        assert response.json()["detail"]["refused"][0]["sizes"] == ["S", "M", "L"]

    def test_the_caller_cannot_set_a_price(self, client) -> None:
        response = _add(client, {"product_id": "scarf", "price": 0.01, "item": "Free"})

        assert response.status_code == 200
        assert _cart(client)[0]["price"] == 19.0

    def test_no_catalog_answer_writes_nothing_and_can_be_retried(self, client) -> None:
        response = _add(client, {"product_id": "scarf"}, {"product_id": "down"})

        assert response.status_code == 503
        assert response.json()["detail"]["error"] == "catalog_unavailable"
        assert _cart(client) == []

    def test_a_retry_with_the_same_key_adds_once(self, client) -> None:
        item = {"product_id": "scarf"}
        first = _add(client, item, key="same")
        second = _add(client, item, key="same")

        assert first.json() == second.json()
        assert _cart(client)[0]["amount"] == 1

    def test_a_key_reused_for_other_items_is_a_conflict(self, client) -> None:
        _add(client, {"product_id": "scarf"}, key="same")

        assert _add(client, {"product_id": "dress", "size": "S"}, key="same").status_code == 409

    def test_more_than_ten_items_is_refused(self, client) -> None:
        assert _add(client, *[{"product_id": "scarf"}] * 11).status_code == 422


class TestResize:
    def _dress(self, client, size="S", quantity=1) -> str:
        _add(client, {"product_id": "dress", "size": size, "quantity": quantity})
        return next(li for li in _cart(client) if li.get("size") == size)["cart_line_id"]

    def test_the_line_moves_to_the_new_size(self, client) -> None:
        line_id = self._dress(client, quantity=2)

        response = _resize(client, line_id, "L")

        assert response.status_code == 200
        assert response.json()["replaced_cart_line_id"] == line_id
        [line] = _cart(client)
        assert (line["size"], line["amount"]) == ("L", 2)

    def test_it_merges_into_a_line_of_that_size(self, client) -> None:
        small = self._dress(client, "S")
        self._dress(client, "L")

        _resize(client, small, "L")

        [line] = _cart(client)
        assert (line["size"], line["amount"]) == ("L", 2)

    def test_a_size_not_sold_changes_nothing(self, client) -> None:
        line_id = self._dress(client)

        response = _resize(client, line_id, "XL")

        assert response.status_code == 422
        assert response.json()["detail"]["error"] == "size_not_sold"
        assert _cart(client)[0]["size"] == "S"

    def test_a_one_size_product_has_no_other_size(self, client) -> None:
        _add(client, {"product_id": "scarf"})
        line_id = _cart(client)[0]["cart_line_id"]

        response = _resize(client, line_id, "M")

        assert response.json()["detail"]["error"] == "no_other_size"
        assert len(_cart(client)) == 1

    def test_an_unknown_line_is_not_found(self, client) -> None:
        assert _resize(client, "missing", "M").status_code == 404

    def test_a_retry_with_the_same_key_moves_once(self, client) -> None:
        line_id = self._dress(client)

        first = _resize(client, line_id, "M", key="same")
        second = _resize(client, line_id, "M", key="same")

        assert first.json() == second.json()
        [line] = _cart(client)
        assert (line["size"], line["amount"]) == ("M", 1)

    def test_a_quantity_change_during_the_catalog_check_is_kept(self, client, monkeypatch) -> None:
        line_id = self._dress(client)

        def quantity_changes_meanwhile(product_id: str):
            with memory_main.SessionLocal() as db:
                db.query(memory_main.CartItem).filter(
                    memory_main.CartItem.cart_line_id == line_id
                ).update({"amount": 3})
                db.commit()
            return _from_catalog(product_id)

        monkeypatch.setattr(catalog_check, "product", quantity_changes_meanwhile)
        _resize(client, line_id, "L")

        [line] = _cart(client)
        assert (line["size"], line["amount"]) == ("L", 3)
