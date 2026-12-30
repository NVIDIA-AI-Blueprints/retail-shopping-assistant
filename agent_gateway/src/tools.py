# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The store's MCP tools: what a personal agent can do without the shopping assistant.

Each call shops for one cart: the one its caller is known to hold (a verified
Poppy shopper's, the same one their conversations use), or else the cart a
`cart_token` names. The gateway issues a new token on the first add without
one, and the agent sends it back after. Cart tokens and checkout links need
the gateway's public address and secret; without them, only a known caller
has a cart.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import Field
from shared.commerce_contracts import (
    AddCartItemsInput,
    CartItemRequest,
    CartLine,
    ChangeCartLineSizeInput,
    CommerceError,
    SearchCatalogInput,
    UpdateCartItemInput,
)

from .checkout import CheckoutLinks
from .identity import MIN_CART_START_KEY_CHARS, Identities
from .mcp import Params, Tool, ToolError
from .products import agent_cart, agent_product
from .store import Store

INSTRUCTIONS = (
    "Tools for this store's catalog and cart. Search with the shopper's own words, then "
    "use a product_id from the results. Prices are in minor units (cents). The first "
    "add_to_cart returns a cart_token: send it with every later cart call, or the shopper "
    "gets a new, empty cart. Agents that send a Poppy-Session header don't need one. "
    "To finish, give the shopper the create_checkout_link URL."
)

MCP_DESCRIPTION = "Product search and details, the cart, and a checkout link, as tools."

CART_TOKEN = Field(
    default=None,
    max_length=64,
    description="The cart_token an earlier add_to_cart returned. Not needed with Poppy.",
)


@dataclass(frozen=True)
class Caller:
    """The cart a verified caller holds, or None for an agent that brings a cart token."""

    cart: int | None = None


class SearchProducts(Params):
    query: str = Field(
        min_length=1, max_length=500, description="What the shopper wants, in plain words."
    )
    limit: int = Field(default=8, ge=1, le=20, description="How many products to return.")


class GetProduct(Params):
    product_id: str = Field(
        min_length=1, max_length=200, description="A product_id from search_products."
    )


class GetCart(Params):
    cart_token: str | None = CART_TOKEN


IDEMPOTENCY_KEY = Field(
    min_length=1,
    max_length=120,
    description=(
        "A new unique string for each change, such as a UUID. To retry a change after "
        "an error or timeout, send it again with the same key: it is made once. A key "
        "already used for a different change is refused. An add_to_cart without a "
        f"cart_token needs at least {MIN_CART_START_KEY_CHARS} characters."
    ),
)


MAX_ITEMS = 10


class CartItem(Params):
    product_id: str = Field(min_length=1, max_length=200, description="The product to add.")
    quantity: int = Field(default=1, ge=1, le=20)
    size: str | None = Field(
        default=None, max_length=32, description="One of the product's sizes, if it has any."
    )


class AddToCart(Params):
    items: list[CartItem] = Field(
        min_length=1, max_length=MAX_ITEMS, description="Everything to add, in one call."
    )
    cart_token: str | None = CART_TOKEN
    idempotency_key: str = IDEMPOTENCY_KEY


class UpdateCartItem(Params):
    cart_line_id: str = Field(min_length=1, max_length=200, description="A line from get_cart.")
    quantity: int = Field(ge=0, le=20, description="The new quantity; 0 removes the line.")
    size: str | None = Field(
        default=None, max_length=32, description="A new size for the line, if it changes."
    )
    cart_token: str | None = CART_TOKEN
    idempotency_key: str = IDEMPOTENCY_KEY


class CreateCheckoutLink(Params):
    cart_token: str | None = CART_TOKEN


def store_tools(
    store: Store,
    identities: Identities | None,
    links: CheckoutLinks | None,
    image_base_url: str | None,
) -> list[Tool]:
    def shown(product: Any) -> dict[str, Any]:
        return agent_product(product.model_dump(), image_base_url)

    def cart_of(
        caller: Caller, token: str | None, *, starting_key: str | None = None
    ) -> tuple[int, str | None]:
        """The cart's key in the memory service, and the token to hand back, if any.

        `starting_key` is the idempotency key of an add that may start a cart.
        """
        if caller.cart is not None:
            return caller.cart, None
        if identities is None:
            raise ToolError("cart_unavailable", "This store's cart is not open to this caller.")
        if token is None and starting_key is not None:
            try:
                token = identities.starting_cart_token(starting_key)
            except ValueError:
                raise ToolError(
                    "invalid_arguments",
                    "Nothing was added. An add_to_cart without a cart_token starts a cart, "
                    f"so its idempotency_key needs at least {MIN_CART_START_KEY_CHARS} "
                    "characters, such as a UUID.",
                ) from None
        if token is None:
            raise ToolError("cart_token_required", "Send the cart_token add_to_cart returned.")
        try:
            return identities.token_cart(token), token
        except ValueError:
            raise ToolError(
                "invalid_cart_token", "This is not a cart_token from this store."
            ) from None

    def with_token(body: dict[str, Any], token: str | None) -> dict[str, Any]:
        return {**body, "cart_token": token} if token else body

    async def search_products(args: SearchProducts, _caller: Caller) -> dict[str, Any]:
        request = SearchCatalogInput(query=args.query, top_k=args.limit)
        result = await asyncio.to_thread(store.search, request)
        if not result.ok:
            raise _failure(result.error)
        return {"products": [shown(p) for p in result.products]}

    async def get_product(args: GetProduct, _caller: Caller) -> dict[str, Any]:
        result = await asyncio.to_thread(store.product, args.product_id)
        if not result.ok or result.product is None:
            raise _failure(result.error)
        product = shown(result.product)
        if result.product.description:
            product["description"] = result.product.description
        return {"product": product}

    async def get_cart(args: GetCart, caller: Caller) -> dict[str, Any]:
        if caller.cart is None and args.cart_token is None:
            return {"cart": {"lines": []}}
        cart_key, token = cart_of(caller, args.cart_token)
        result = await asyncio.to_thread(store.cart, cart_key)
        if not result.ok or result.cart is None:
            raise _failure(result.error)
        return with_token({"cart": agent_cart(result.cart.model_dump())}, token)

    async def add_to_cart(args: AddToCart, caller: Caller) -> dict[str, Any]:
        cart_key, token = cart_of(caller, args.cart_token, starting_key=args.idempotency_key)
        request = AddCartItemsInput(
            user_id=str(cart_key),
            items=[
                CartItemRequest(product_id=i.product_id, quantity=i.quantity, size=i.size)
                for i in args.items
            ],
            idempotency_key=args.idempotency_key,
        )
        result = await asyncio.to_thread(store.add, request)
        if not result.ok:
            refused = (result.error.details if result.error else {}).get("refused")
            if refused:
                raise ToolError(
                    refused[0]["error"],
                    "Nothing was added. " + " ".join(r["message"] for r in refused),
                    {"refused": refused},
                )
            raise _failure(result.error)
        return with_token({"cart_lines": [_line(line) for line in result.lines]}, token)

    async def update_cart_item(args: UpdateCartItem, caller: Caller) -> dict[str, Any]:
        cart_key, token = cart_of(caller, args.cart_token)
        key = args.idempotency_key
        if args.size:
            if args.quantity == 0:
                raise ToolError("invalid_arguments", "Quantity 0 removes the line; leave out size.")
            moved = await asyncio.to_thread(
                store.resize,
                ChangeCartLineSizeInput(
                    user_id=str(cart_key),
                    cart_line_id=args.cart_line_id,
                    size=args.size,
                    quantity=args.quantity,
                    idempotency_key=key,
                ),
            )
            if not moved.ok or moved.changed_line is None:
                raise _failure(moved.error)
            body: dict[str, Any] = {"removed": False, "cart_line": _line(moved.changed_line)}
            if moved.changed_line.cart_line_id != args.cart_line_id:
                body["replaced_cart_line_id"] = args.cart_line_id
            return with_token(body, token)
        result = await asyncio.to_thread(
            store.set_quantity,
            UpdateCartItemInput(
                user_id=str(cart_key),
                cart_line_id=args.cart_line_id,
                quantity=args.quantity,
                idempotency_key=key,
            ),
        )
        if not result.ok:
            raise _failure(result.error)
        line = result.changed_line
        body = {"cart_line": _line(line)} if line else {}
        return with_token({"removed": line is None, **body}, token)

    async def create_checkout_link(args: CreateCheckoutLink, caller: Caller) -> dict[str, Any]:
        cart_key, token = cart_of(caller, args.cart_token)
        url, expires = links.expiring_link(cart_key)
        expires_at = datetime.fromtimestamp(expires, UTC).isoformat().replace("+00:00", "Z")
        return with_token({"url": url, "expires_at": expires_at}, token)

    tools = [
        Tool(
            "search_products",
            "Search products",
            "Find products in this store's catalog that match a description.",
            SearchProducts,
            search_products,
        ),
        Tool(
            "get_product",
            "Get a product",
            "One product's details, including the sizes it is sold in.",
            GetProduct,
            get_product,
        ),
        Tool(
            "get_cart",
            "Get the cart",
            "The shopper's cart: each line's product, size, quantity and price.",
            GetCart,
            get_cart,
        ),
        Tool(
            "add_to_cart",
            "Add to cart",
            "Add products to the shopper's cart, all in one call. Name, price and image "
            "come from the catalog. A product sold in sizes needs one of them. If any item "
            "can't be added, nothing is, and each refusal is listed. Adding a product "
            "already in the cart in the same size adds to its quantity.",
            AddToCart,
            add_to_cart,
            read_only=False,
        ),
        Tool(
            "update_cart_item",
            "Change a cart line",
            "Set a cart line's quantity; 0 removes it. With a new size, the line moves "
            "to that size.",
            UpdateCartItem,
            update_cart_item,
            read_only=False,
            destructive=True,
        ),
    ]
    if links is not None:
        tools.append(
            Tool(
                "create_checkout_link",
                "Get a checkout link",
                "A link the shopper opens in a browser to see this cart and finish on the "
                "store's website. Give it to the shopper with when it expires (expires_at).",
                CreateCheckoutLink,
                create_checkout_link,
            )
        )
    return tools


def _line(line: CartLine) -> dict[str, Any]:
    return agent_cart({"lines": [line.model_dump()]})["lines"][0]


def _failure(error: CommerceError | None) -> ToolError:
    """The store's error without its internals; only the sizes sold are passed on."""
    if error is None:
        return ToolError("store_unavailable", "The store could not answer. Try again.")
    sizes = error.details.get("sizes")
    return ToolError(error.code, error.message, {"sizes": sizes} if sizes else None)
