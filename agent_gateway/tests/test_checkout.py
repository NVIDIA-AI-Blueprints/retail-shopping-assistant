# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi.testclient import TestClient
from shared.commerce_contracts import Cart, CartLine, GetCartResult, Money

from src.checkout import CheckoutLinks, LinkInvalid
from src.main import create_app
from src.settings import Settings
from tests.fake_agent import SECRET
from tests.fake_store import FakeStore

STORE = "https://shop.example.com"
NOW = 1_800_000_000


def _links(now: float = NOW) -> CheckoutLinks:
    return CheckoutLinks(SECRET, STORE, ttl_s=3600, clock=lambda: now)


def _token(link: str) -> str:
    return link.removeprefix(f"{STORE}/cart/")


def test_a_link_names_its_cart_until_it_expires():
    link = _links().link(42)

    assert link.startswith(f"{STORE}/cart/")
    assert _links(NOW + 3599).cart_key(_token(link)) == 42
    with pytest.raises(LinkInvalid, match="expired"):
        _links(NOW + 3600).cart_key(_token(link))


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t.replace("42.", "43.", 1),
        lambda t: "42." + str(NOW + 10**6) + "." + t.split(".")[2],
        lambda t: t[:-1] + ("0" if t[-1] != "0" else "1"),
        lambda t: "not-a-link",
    ],
)
def test_an_edited_link_is_refused(edit):
    with pytest.raises(LinkInvalid):
        _links().cart_key(edit(_token(_links().link(42))))


def _client(cart_result: GetCartResult) -> tuple[TestClient, list[int]]:
    store = FakeStore(cart_result)
    settings = Settings(public_base_url=STORE, id_secret=SECRET, store_name="Demo <Store>")
    app = create_app(settings, store=store)
    return TestClient(app), store.carts_read


CART = Cart(
    user_id="42",
    lines=[
        CartLine(
            cart_line_id="l1",
            product_id="p1",
            display_name="Travel <Pant>",
            quantity=2,
            size="M",
            unit_price=Money(amount=49.9),
        )
    ],
    subtotal=Money(amount=99.8),
)


def test_the_cart_page_shows_the_linked_cart_escaped_and_uncached():
    client, read = _client(GetCartResult(ok=True, cart=CART))
    token = _token(client.app.state.checkout_links.link(42))

    response = client.get(f"/cart/{token}")

    assert response.status_code == 200
    assert read == [42]
    assert "Travel &lt;Pant&gt; (size M)" in response.text
    assert "99.80 USD" in response.text
    assert "Demo &lt;Store&gt;" in response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_a_bad_link_reads_no_cart():
    client, read = _client(GetCartResult(ok=True, cart=CART))

    response = client.get("/cart/42.1.deadbeef")

    assert response.status_code == 404
    assert "expired" in response.text
    assert read == []


def test_a_cart_that_cannot_be_read_is_a_retry_page():
    client, _ = _client(GetCartResult(ok=False))
    token = _token(client.app.state.checkout_links.link(42))

    assert client.get(f"/cart/{token}").status_code == 503
