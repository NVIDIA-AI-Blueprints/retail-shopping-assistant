# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cart changes through the store's cart service, for the assistant and the website.

The cart service checks every add and size change against the catalog, so the
shopping assistant, the website and a shopper's own agent coming through the
agent gateway all get the same answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shared.commerce_contracts import (
    AddCartItemsInput,
    AddCartItemsResult,
    CartItemRequest,
    CartLineRemoval,
    CartMutationResult,
    ChangeCartLineSizeInput,
    RemoveCartLinesInput,
    RemoveCartLinesResult,
    UpdateCartItemInput,
)
from shared.commerce_tools import (
    add_cart_items,
    change_cart_line_size,
    remove_cart_lines,
    update_cart_item,
)

TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Item:
    product_id: str
    quantity: int = 1
    size: str | None = None


class CartService:
    def __init__(self, url: str, *, timeout_s: float = TIMEOUT_S, session: Any | None = None):
        self._url = url
        self._timeout_s = timeout_s
        self._session = session

    def add(
        self, cart_user_id: int, items: list[Item], *, idempotency_key: str
    ) -> AddCartItemsResult:
        """Add every item or none; the cart service takes names and prices from the catalog."""
        request = AddCartItemsInput(
            user_id=str(cart_user_id),
            items=[CartItemRequest(**vars(item)) for item in items],
            idempotency_key=idempotency_key,
        )
        return add_cart_items(request, self._url, **self._options())

    def set_quantity(
        self, cart_user_id: int, *, cart_line_id: str, quantity: int, idempotency_key: str
    ) -> CartMutationResult:
        """Set a line's quantity; 0 removes it."""
        request = UpdateCartItemInput(
            user_id=str(cart_user_id),
            cart_line_id=cart_line_id,
            quantity=quantity,
            idempotency_key=idempotency_key,
        )
        return update_cart_item(request, self._url, **self._options())

    def remove(
        self,
        cart_user_id: int,
        lines: list[tuple[str, int | None]],
        *,
        idempotency_key: str,
    ) -> RemoveCartLinesResult:
        """Remove from every (cart_line_id, quantity) or none; None takes the whole line."""
        request = RemoveCartLinesInput(
            user_id=str(cart_user_id),
            lines=[CartLineRemoval(cart_line_id=line, quantity=qty) for line, qty in lines],
            idempotency_key=idempotency_key,
        )
        return remove_cart_lines(request, self._url, **self._options())

    def change_size(
        self,
        cart_user_id: int,
        *,
        cart_line_id: str,
        quantity: int,
        size: str,
        idempotency_key: str,
    ) -> CartMutationResult:
        """Move a line to another size in one step; the changed line holds the items now."""
        request = ChangeCartLineSizeInput(
            user_id=str(cart_user_id),
            cart_line_id=cart_line_id,
            size=size,
            quantity=quantity,
            idempotency_key=idempotency_key,
        )
        return change_cart_line_size(request, self._url, **self._options())

    def _options(self) -> dict[str, Any]:
        return {"timeout_seconds": self._timeout_s, "session": self._session}
