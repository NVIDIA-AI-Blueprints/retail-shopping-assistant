# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The store's cart service over a list of memory-service cart lines.

It keeps the cart service's rules: an add of a product and size the cart holds
merges into that line, quantity 0 removes a line, a size change moves the line
in one step, and a key it has seen replays its first answer.
"""

from __future__ import annotations

from typing import Any

from orchestrator.src.agenttypes import Cart
from orchestrator.src.cart_service import Item
from shared.commerce_contracts import (
    AddCartItemsResult,
    CartLine,
    CartMutationResult,
    CommerceError,
    RemoveCartLinesResult,
)


class FakeCartService:
    def __init__(
        self,
        lines: list[dict[str, Any]] | None = None,
        *,
        names: dict[str, str] | None = None,
        price: float = 0.0,
    ) -> None:
        self.lines = lines if lines is not None else []
        self.names = names or {}
        self.price = price
        #: ("add", Item, key), ("set", cart_line_id, quantity, key),
        #: ("remove", [(cart_line_id, quantity)], key) and
        #: ("size", cart_line_id, quantity, size, key), in call order.
        self.calls: list[tuple[Any, ...]] = []
        #: Every item written, in order.
        self.adds: list[Item] = []
        #: An error to answer with instead, by "add", "set", "remove" or "size".
        self.fail: dict[str, CommerceError] = {}
        self._ledger: dict[str, Any] = {}

    def read(self, _user_id: int) -> Cart:
        """The cart as the memory service reads it back."""
        return Cart(contents=[dict(line) for line in self.lines])

    def add(
        self, _cart_user_id: int, items: list[Item], *, idempotency_key: str
    ) -> AddCartItemsResult:
        if idempotency_key in self._ledger:
            return self._ledger[idempotency_key]
        if "add" in self.fail:
            return AddCartItemsResult(ok=False, error=self.fail["add"])
        lines = [self._put(item, f"{idempotency_key}:{i}") for i, item in enumerate(items)]
        self._ledger[idempotency_key] = AddCartItemsResult(ok=True, lines=lines)
        return self._ledger[idempotency_key]

    def set_quantity(
        self, _cart_user_id: int, *, cart_line_id: str, quantity: int, idempotency_key: str
    ) -> CartMutationResult:
        if idempotency_key in self._ledger:
            return self._ledger[idempotency_key]
        self.calls.append(("set", cart_line_id, quantity, idempotency_key))
        result = self._set(cart_line_id, quantity, self.fail.get("set"))
        self._ledger[idempotency_key] = result
        return result

    def remove(
        self,
        _cart_user_id: int,
        lines: list[tuple[str, int | None]],
        *,
        idempotency_key: str,
    ) -> RemoveCartLinesResult:
        if idempotency_key in self._ledger:
            return self._ledger[idempotency_key]
        self.calls.append(("remove", list(lines), idempotency_key))
        if "remove" in self.fail:
            return RemoveCartLinesResult(ok=False, error=self.fail["remove"])
        held = {line["cart_line_id"]: line for line in self.lines}
        if any(line_id not in held for line_id, _ in lines):
            error = CommerceError(code="cart_line_not_found", message="No such line.")
            return RemoveCartLinesResult(ok=False, error=error)
        for line_id, quantity in lines:
            line = held[line_id]
            line["amount"] -= min(line["amount"], quantity or line["amount"])
            if line["amount"] == 0:
                self.lines.remove(line)
        self._ledger[idempotency_key] = RemoveCartLinesResult(ok=True)
        return self._ledger[idempotency_key]

    def change_size(
        self,
        _cart_user_id: int,
        *,
        cart_line_id: str,
        quantity: int,
        size: str,
        idempotency_key: str,
    ) -> CartMutationResult:
        self.calls.append(("size", cart_line_id, quantity, size, idempotency_key))
        held = next(line for line in self.lines if line["cart_line_id"] == cart_line_id)
        if "size" in self.fail:
            return CartMutationResult(ok=False, error=self.fail["size"])
        self.lines.remove(held)
        moved = self._put(Item(held["product_id"], quantity, size), idempotency_key, record=False)
        return CartMutationResult(ok=True, changed_line=moved)

    def _put(self, item: Item, key: str, *, record: bool = True) -> CartLine:
        if record:
            self.calls.append(("add", item, key))
            self.adds.append(item)
        line = next(
            (
                line
                for line in self.lines
                if line["product_id"] == item.product_id and line.get("size") == item.size
            ),
            None,
        )
        if line is None:
            line = {
                "cart_line_id": f"line_new_{item.size}",
                "product_id": item.product_id,
                "item": self.names.get(item.product_id, item.product_id),
                "amount": 0,
                "price": self.price,
                **({"size": item.size} if item.size else {}),
            }
            self.lines.append(line)
        line["amount"] += item.quantity
        return _cart_line(line)

    def _set(
        self, cart_line_id: str, quantity: int, error: CommerceError | None
    ) -> CartMutationResult:
        if error is not None:
            return CartMutationResult(ok=False, error=error)
        line = next((li for li in self.lines if li["cart_line_id"] == cart_line_id), None)
        if line is None:
            error = CommerceError(code="cart_line_not_found", message="No such line.")
            return CartMutationResult(ok=False, error=error)
        if quantity == 0:
            self.lines.remove(line)
            return CartMutationResult(ok=True)
        line["amount"] = quantity
        return CartMutationResult(ok=True, changed_line=_cart_line(line))


def _cart_line(line: dict[str, Any]) -> CartLine:
    return CartLine(
        cart_line_id=line["cart_line_id"],
        product_id=line["product_id"],
        display_name=line["item"],
        quantity=line["amount"],
        size=line.get("size"),
    )
