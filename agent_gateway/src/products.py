# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How products and carts look to a personal agent, the same on every channel.

Prices are in minor units (cents), as UCP sends them; this assumes a currency
with two decimal places.
"""

from __future__ import annotations

from typing import Any

from shared.commerce_tools import ONE_SIZE, catalog_sizes


def agent_product(product: dict[str, Any], image_base_url: str | None) -> dict[str, Any]:
    """What an agent needs to name, show and add a product; no internal fields.

    Relative image paths are made absolute with `image_base_url`, and dropped
    without one.
    """
    shown: dict[str, Any] = {
        "product_id": product.get("product_id"),
        "name": product.get("display_name"),
    }
    for key in ("category", "brand", "group"):
        if product.get(key):
            shown[key] = product[key]
    if price := agent_price(product.get("price")):
        shown["price"] = price
    image = product.get("image_url")
    if isinstance(image, str) and image:
        if image.startswith("https://"):
            shown["image_url"] = image
        elif image.startswith("/") and image_base_url:
            shown["image_url"] = f"{image_base_url.rstrip('/')}{image}"
    sizes = catalog_sizes(product)
    if sizes and sizes != [ONE_SIZE]:
        shown["sizes"] = sizes
    return shown


def agent_cart(cart: dict[str, Any]) -> dict[str, Any]:
    """A cart's lines, by the `cart_line_id` an agent changes them with."""
    lines = []
    for line in cart.get("lines") or []:
        shown = {
            "cart_line_id": line["cart_line_id"],
            "product_id": line["product_id"],
            "name": line["display_name"],
            "quantity": line["quantity"],
        }
        if line.get("size"):
            shown["size"] = line["size"]
        if price := agent_price(line.get("unit_price")):
            shown["unit_price"] = price
        lines.append(shown)
    shown_cart: dict[str, Any] = {"lines": lines}
    if subtotal := agent_price(cart.get("subtotal")):
        shown_cart["subtotal"] = subtotal
    return shown_cart


def agent_price(price: Any) -> dict[str, Any] | None:
    if isinstance(price, dict) and isinstance(price.get("amount"), int | float):
        return {"amount": round(price["amount"] * 100), "currency": price.get("currency") or "USD"}
    return None
