# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the catalog allows a cart to hold: the product, its price, its sizes, its stock.

The cart takes a product ID, a size and a quantity, and nothing else from the
caller: the name and price come from the catalog. Every caller, the store's
website, its assistant or a shopper's own agent, gets the same answer.
"""

from __future__ import annotations

import os

from shared.commerce_contracts import (
    AddCartItemInput,
    AddCatalogItemInput,
    CommerceError,
    GetProductDetailsInput,
    ProductDetail,
)
from shared.commerce_tools import get_product_details, vet_catalog_item, vet_size_change

TIMEOUT_S = 10.0


class CatalogUnavailable(Exception):
    """The catalog could not answer, so nothing may be written."""


def catalog_url() -> str:
    return os.environ.get("CATALOG_RETRIEVER_URL") or "http://catalog-retriever:8010"


def product(product_id: str) -> ProductDetail | CommerceError:
    """The product, or why the catalog does not sell it."""
    detail = get_product_details(
        GetProductDetailsInput(product_id=product_id), catalog_url(), timeout_seconds=TIMEOUT_S
    )
    if detail.ok and detail.product is not None:
        return detail.product
    if detail.error is not None and detail.error.code == "product_not_found":
        return CommerceError(
            code="product_not_found", message=f"No product '{product_id}' in the catalog."
        )
    raise CatalogUnavailable(detail.error.message if detail.error else "No catalog answer.")


def vet_add(request: AddCatalogItemInput) -> AddCartItemInput | CommerceError:
    found = product(request.product_id)
    return found if isinstance(found, CommerceError) else vet_catalog_item(request, found)


def vet_resize(request: AddCatalogItemInput) -> AddCartItemInput | CommerceError:
    found = product(request.product_id)
    return found if isinstance(found, CommerceError) else vet_size_change(request, found)
