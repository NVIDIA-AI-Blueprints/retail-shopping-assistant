# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkout links: where an agent sends its shopper to see the cart and finish.

A link names a cart and an expiry, signed with the gateway secret, so a
shopper can open their cart in a browser without signing in, and nobody can
make a link to another cart or keep one alive longer. The page is read-only:
this demo store takes no orders.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from collections.abc import Callable
from html import escape

from shared.commerce_contracts import Cart


class LinkInvalid(Exception):
    pass


class CheckoutLinks:
    def __init__(
        self,
        secret: str,
        public_base_url: str,
        ttl_s: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = secret.encode()
        self._base = public_base_url.rstrip("/")
        self._ttl_s = ttl_s
        self._clock = clock

    def link(self, cart_key: int) -> str:
        return self.expiring_link(cart_key)[0]

    def expiring_link(self, cart_key: int) -> tuple[str, int]:
        """The link and when it stops working, in seconds since the epoch."""
        expires = int(self._clock()) + self._ttl_s
        return f"{self._base}/cart/{cart_key}.{expires}.{self._sign(cart_key, expires)}", expires

    def cart_key(self, token: str) -> int:
        """The cart a link names, if it is genuine and has not expired."""
        try:
            cart, expires, signature = token.split(".")
            cart_key, expiry = int(cart), int(expires)
        except ValueError:
            raise LinkInvalid("malformed") from None
        if not hmac.compare_digest(signature, self._sign(cart_key, expiry)):
            raise LinkInvalid("bad signature")
        if expiry <= self._clock():
            raise LinkInvalid("expired")
        return cart_key

    def _sign(self, cart_key: int, expires: int) -> str:
        message = f"checkout-link\x00{cart_key}\x00{expires}".encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()[:32]


def cart_page(store_name: str, cart: Cart) -> str:
    rows = "".join(
        "<tr><td>{name}{size}</td><td>{qty}</td><td>{price}</td></tr>".format(
            name=escape(line.display_name),
            size=f" (size {escape(line.size)})" if line.size else "",
            qty=line.quantity,
            price=_money(line.unit_price.amount, line.unit_price.currency)
            if line.unit_price
            else "",
        )
        for line in cart.lines
    )
    body = (
        f"<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>{rows}</table>"
        if cart.lines
        else "<p>Your cart is empty.</p>"
    )
    subtotal = (
        f"<p>Subtotal: {_money(cart.subtotal.amount, cart.subtotal.currency)}</p>"
        if cart.lines and cart.subtotal
        else ""
    )
    return _page(
        store_name,
        f"<h1>Your cart</h1>{body}{subtotal}"
        "<p>This is a demo store, so checkout ends here and no order is placed.</p>",
    )


def expired_page(store_name: str) -> str:
    return _page(
        store_name,
        "<h1>This link has expired</h1><p>Ask your assistant for a new link to your cart.</p>",
    )


def unavailable_page(store_name: str) -> str:
    return _page(
        store_name,
        "<h1>Your cart can't be shown right now</h1><p>Please try the link again shortly.</p>",
    )


def _money(amount: float, currency: str) -> str:
    return f"{amount:.2f} {escape(currency)}"


def _page(store_name: str, content: str) -> str:
    title = escape(store_name)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title></head><body><p>{title}</p>{content}</body></html>"
    )
