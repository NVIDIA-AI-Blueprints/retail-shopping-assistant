# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The store actions the gateway runs without the shopping assistant, through
the store's shared commerce code. The cart service applies the cart's rules."""

from __future__ import annotations

from shared.commerce_contracts import (
    AddCartItemsInput,
    AddCartItemsResult,
    CartMutationResult,
    ChangeCartLineSizeInput,
    GetCartInput,
    GetCartResult,
    GetProductDetailsInput,
    GetProductDetailsResult,
    SearchCatalogInput,
    SearchCatalogResult,
    UpdateCartItemInput,
)
from shared.commerce_tools import (
    add_cart_items,
    change_cart_line_size,
    get_cart,
    get_product_details,
    search_catalog,
    update_cart_item,
)

TIMEOUT_S = 10.0


class Store:
    def __init__(self, catalog_retriever_url: str, memory_retriever_url: str) -> None:
        self._catalog = catalog_retriever_url
        self._memory = memory_retriever_url

    def search(self, request: SearchCatalogInput) -> SearchCatalogResult:
        return search_catalog(request, self._catalog, timeout_seconds=TIMEOUT_S)

    def product(self, product_id: str) -> GetProductDetailsResult:
        return get_product_details(
            GetProductDetailsInput(product_id=product_id), self._catalog, timeout_seconds=TIMEOUT_S
        )

    def cart(self, cart_key: int) -> GetCartResult:
        return get_cart(
            GetCartInput(user_id=str(cart_key)), self._memory, timeout_seconds=TIMEOUT_S
        )

    def add(self, request: AddCartItemsInput) -> AddCartItemsResult:
        """Every item or none, each checked against the catalog by the cart service."""
        return add_cart_items(request, self._memory, timeout_seconds=TIMEOUT_S)

    def resize(self, request: ChangeCartLineSizeInput) -> CartMutationResult:
        return change_cart_line_size(request, self._memory, timeout_seconds=TIMEOUT_S)

    def set_quantity(self, request: UpdateCartItemInput) -> CartMutationResult:
        return update_cart_item(request, self._memory, timeout_seconds=TIMEOUT_S)
