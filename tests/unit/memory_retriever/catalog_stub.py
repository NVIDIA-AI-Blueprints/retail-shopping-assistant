# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A catalog for cart tests, and an add that puts a product in it first.

The cart takes its names and prices from the catalog, so a test that wants
"Silk Dress at 49.99" in a cart puts that product in this catalog and then
adds it by ID, as any caller would.
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from memory_retriever.src import catalog_check
from shared.commerce_contracts import CommerceError, Money, ProductDetail

DEFAULT_PRICE = 10.0


class Catalog:
    def __init__(self) -> None:
        self.products: dict[str, dict[str, Any]] = {}

    def stock(self, product_id: str, name: str, price: float | None, size: str | None) -> None:
        """Make the catalog sell this product, at this price, in this size too."""
        entry = self.products.setdefault(
            product_id, {"name": name, "price": DEFAULT_PRICE, "sizes": []}
        )
        entry["name"] = name
        if price is not None:
            entry["price"] = price
        if size and size not in entry["sizes"]:
            entry["sizes"].append(size)

    def product(self, product_id: str) -> ProductDetail | CommerceError:
        entry = self.products.get(product_id)
        if entry is None:
            return CommerceError(code="product_not_found", message=f"No '{product_id}'.")
        return ProductDetail(
            product_id=product_id,
            display_name=entry["name"],
            price=Money(amount=entry["price"]),
            attributes={"sizes": list(entry["sizes"])} if entry["sizes"] else {},
        )


class Added:
    """The answer to one add, shaped as `cart_line` for the line it wrote."""

    def __init__(self, response: Any) -> None:
        self.status_code = response.status_code
        self.text = response.text
        self._body = response.json()

    def json(self) -> Any:
        if self.status_code == 200:
            return {**self._body, "cart_line": self._body["cart_lines"][0]}
        return self._body


def install(monkeypatch: Any) -> Catalog:
    catalog = Catalog()
    monkeypatch.setattr(catalog_check, "product", catalog.product)
    return catalog


def add_line(client: TestClient, catalog: Catalog, user_id: int, line: dict[str, Any]) -> Added:
    """Add `amount` of `item` (with `price` and `size`, if given) under `idempotency_key`."""
    product_id = line["product_id"]
    catalog.stock(product_id, line["item"], line.get("price"), line.get("size"))
    item = {"product_id": product_id, "quantity": line["amount"]}
    if line.get("size"):
        item["size"] = line["size"]
    body = {"items": [item], "idempotency_key": line["idempotency_key"]}
    return Added(client.post(f"/user/{user_id}/cart/items", json=body))
