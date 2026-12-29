# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A store for tests: canned results, and a record of what was asked.

Its cart applies the cart service's rules through the same shared code: each
add is checked against `products`, and either every item is added or none.
"""

from __future__ import annotations

from shared.commerce_contracts import (
    AddCartItemsInput,
    AddCartItemsResult,
    AddCatalogItemInput,
    CartLine,
    CartMutationResult,
    ChangeCartLineSizeInput,
    CommerceError,
    GetCartResult,
    GetProductDetailsResult,
    ProductDetail,
    SearchCatalogInput,
    SearchCatalogResult,
    UpdateCartItemInput,
)
from shared.commerce_tools import vet_catalog_item, vet_size_change


class FakeStore:
    def __init__(
        self, cart: GetCartResult | None = None, products: list[ProductDetail] = ()
    ) -> None:
        self.cart_result = cart or GetCartResult(ok=False)
        self.products = {p.product_id: p for p in products}
        self.carts_read: list[int] = []
        self.searches: list[SearchCatalogInput] = []
        self.adds: list[AddCartItemsInput] = []
        self.fail_add = False
        self.resizes: list[ChangeCartLineSizeInput] = []
        self.updates: list[UpdateCartItemInput] = []

    def search(self, request: SearchCatalogInput) -> SearchCatalogResult:
        self.searches.append(request)
        return SearchCatalogResult(ok=True, products=list(self.products.values()))

    def product(self, product_id: str) -> GetProductDetailsResult:
        if product_id not in self.products:
            return GetProductDetailsResult(
                ok=False,
                error=CommerceError(code="product_not_found", message="Search again."),
            )
        return GetProductDetailsResult(ok=True, product=self.products[product_id])

    def cart(self, cart_key: int) -> GetCartResult:
        self.carts_read.append(cart_key)
        return self.cart_result

    def add(self, request: AddCartItemsInput) -> AddCartItemsResult:
        if self.fail_add:
            error = CommerceError(code="cart_update_failed", message="Down.", retryable=True)
            return AddCartItemsResult(ok=False, error=error)
        lines, refused = [], []
        for index, item in enumerate(request.items):
            vetted = self._vet(request.user_id, item.product_id, item.quantity, item.size)
            if isinstance(vetted, CommerceError):
                sizes = vetted.details.get("sizes")
                refused.append(
                    {
                        "index": index,
                        "product_id": item.product_id,
                        "error": vetted.code,
                        "message": vetted.message,
                        **({"sizes": sizes} if sizes else {}),
                    }
                )
            else:
                lines.append(_line(f"l-{vetted.product_id}", vetted))
        if refused:
            error = CommerceError(
                code="refused", message="Nothing was added.", details={"refused": refused}
            )
            return AddCartItemsResult(ok=False, error=error)
        self.adds.append(request)
        return AddCartItemsResult(ok=True, lines=lines)

    def resize(self, request: ChangeCartLineSizeInput) -> CartMutationResult:
        self.resizes.append(request)
        cart = self.cart_result.cart
        held = next(
            (li for li in (cart.lines if cart else []) if li.cart_line_id == request.cart_line_id),
            None,
        )
        if held is None:
            error = CommerceError(code="cart_line_not_found", message="No such line.")
            return CartMutationResult(ok=False, error=error)
        quantity = request.quantity or held.quantity
        product = self.products[held.product_id]
        vetted = vet_size_change(
            AddCatalogItemInput(
                user_id=request.user_id,
                product_id=held.product_id,
                quantity=quantity,
                size=request.size,
                idempotency_key=request.idempotency_key,
            ),
            product,
        )
        if isinstance(vetted, CommerceError):
            return CartMutationResult(ok=False, error=vetted)
        same = (held.size or "").casefold() == (vetted.size or "").casefold()
        line_id = held.cart_line_id if same else f"l-{held.product_id}-{vetted.size}"
        return CartMutationResult(ok=True, changed_line=_line(line_id, vetted))

    def set_quantity(self, request: UpdateCartItemInput) -> CartMutationResult:
        self.updates.append(request)
        if request.quantity == 0:
            return CartMutationResult(ok=True)
        line = CartLine(
            cart_line_id=request.cart_line_id,
            product_id="p-1",
            display_name="Black Midi Dress",
            quantity=request.quantity,
        )
        return CartMutationResult(ok=True, changed_line=line)

    def _vet(self, user_id: str, product_id: str, quantity: int, size: str | None):
        if product_id not in self.products:
            return CommerceError(code="product_not_found", message=f"No '{product_id}'.")
        request = AddCatalogItemInput(
            user_id=user_id,
            product_id=product_id,
            quantity=quantity,
            size=size,
            idempotency_key="fake",
        )
        return vet_catalog_item(request, self.products[product_id])


def _line(cart_line_id: str, item) -> CartLine:
    return CartLine(
        cart_line_id=cart_line_id,
        product_id=item.product_id,
        display_name=item.display_name or item.product_id,
        quantity=item.quantity,
        size=item.size,
        unit_price=item.unit_price,
    )
