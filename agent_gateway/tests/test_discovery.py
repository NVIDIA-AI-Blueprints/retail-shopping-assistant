# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi.testclient import TestClient

from src.main import create_app
from src.settings import Settings, SettingsError

SECRET = "s" * 32


def _poppy_json(public_base_url: str) -> dict:
    settings = Settings.from_env({"PUBLIC_BASE_URL": public_base_url, "POPPY_ID_SECRET": SECRET})
    response = TestClient(create_app(settings)).get("/.well-known/poppy.json")
    assert response.status_code == 200
    return response.json()


def test_document_offers_signed_out_conversations_and_tools():
    doc = _poppy_json("https://shop.example.com")

    assert doc["protocol_version"] == "1.0"
    assert doc["organization"]["domain"] == "shop.example.com"
    assert doc["agent"]["protocols"] == [
        {
            "type": "poppy",
            "endpoint": "https://shop.example.com/poppy/conversations",
            "description": doc["agent"]["protocols"][0]["description"],
        }
    ]
    assert doc["agent"]["protocols"][0]["description"]
    assert doc["web"] == {"disabled": True}
    assert "auth" not in doc
    assert doc["apis"] == [
        {
            "type": "mcp",
            "url": "https://shop.example.com/mcp",
            "description": doc["apis"][0]["description"],
        }
    ]
    assert doc["apis"][0]["description"]


@pytest.mark.parametrize(
    ("public_base_url", "domain", "endpoint"),
    [
        (
            "https://Shop.Example.com/",
            "shop.example.com",
            "https://shop.example.com/poppy/conversations",
        ),
        (
            "https://shop.example.com:443",
            "shop.example.com",
            "https://shop.example.com/poppy/conversations",
        ),
        (
            "https://shop.example.com:8443",
            "shop.example.com:8443",
            "https://shop.example.com:8443/poppy/conversations",
        ),
    ],
)
def test_domain_is_lowercase_host_with_port_unless_443(public_base_url, domain, endpoint):
    doc = _poppy_json(public_base_url)

    assert doc["organization"]["domain"] == domain
    assert doc["agent"]["protocols"][0]["endpoint"] == endpoint


@pytest.mark.parametrize(
    "public_base_url",
    [
        "http://shop.example.com",
        "https://shop.example.com/store",
        "https://shop.example.com/?a=1",
        "https://user@shop.example.com",
        "shop.example.com",
    ],
)
def test_bad_public_base_url_stops_startup(public_base_url):
    with pytest.raises(SettingsError):
        Settings.from_env({"PUBLIC_BASE_URL": public_base_url, "POPPY_ID_SECRET": SECRET})


def test_without_a_public_address_there_is_no_front_door():
    settings = Settings.from_env({})
    client = TestClient(create_app(settings))
    tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})

    assert settings.public_base_url is None
    assert client.get("/health").status_code == 200
    for path in ("/.well-known/poppy.json", "/cart/1.2.3"):
        assert client.get(path).status_code == 404
    assert client.post("/poppy/conversations", json={}).status_code == 404
    assert "create_checkout_link" not in [t["name"] for t in tools.json()["result"]["tools"]]


@pytest.mark.parametrize("secret", [None, "", "too-short"])
def test_missing_or_short_id_secret_stops_startup(secret):
    env = {"PUBLIC_BASE_URL": "https://shop.example.com"}
    if secret is not None:
        env["POPPY_ID_SECRET"] = secret

    with pytest.raises(SettingsError, match="POPPY_ID_SECRET"):
        Settings.from_env(env)


def test_image_base_url_must_be_https():
    with pytest.raises(SettingsError, match="PRODUCT_IMAGE_BASE_URL"):
        Settings.from_env(
            {
                "PUBLIC_BASE_URL": "https://shop.example.com",
                "POPPY_ID_SECRET": SECRET,
                "PRODUCT_IMAGE_BASE_URL": "http://storefront.example.com",
            }
        )


def test_store_name_and_description_are_configurable():
    settings = Settings.from_env(
        {
            "PUBLIC_BASE_URL": "https://shop.example.com",
            "POPPY_ID_SECRET": SECRET,
            "STORE_NAME": "Test Store",
            "AGENT_DESCRIPTION": "Ask about our test products",
        }
    )
    doc = TestClient(create_app(settings)).get("/.well-known/poppy.json").json()

    assert doc["organization"]["name"] == "Test Store"
    assert doc["agent"]["protocols"][0]["description"] == "Ask about our test products"


def test_poppy_json_may_be_cached_for_five_minutes():
    settings = Settings(public_base_url="https://shop.example.com", id_secret=SECRET)

    response = TestClient(create_app(settings)).get("/.well-known/poppy.json")

    assert response.headers["cache-control"] == "public, max-age=300"
