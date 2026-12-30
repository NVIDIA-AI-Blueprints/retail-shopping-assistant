# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from src.products import agent_product

PANT = {
    "product_id": "generated:abc123",
    "display_name": "Travel Pant",
    "description": "internal",
    "category": "pants",
    "price": {"amount": 49.9, "currency": "USD"},
    "image_url": "/images/pant.jpg",
    "availability": "unknown",
    "attributes": {"sizes": ["S", "M"], "catalog_text": "internal"},
}


def test_an_agent_sees_cents_sizes_and_an_absolute_image():
    assert agent_product(PANT, "https://shop.example.com/") == {
        "product_id": "generated:abc123",
        "name": "Travel Pant",
        "category": "pants",
        "price": {"amount": 4990, "currency": "USD"},
        "image_url": "https://shop.example.com/images/pant.jpg",
        "sizes": ["S", "M"],
    }


def test_one_size_and_unpriced_products_carry_neither():
    one_size = {**PANT, "price": None, "attributes": {"sizes": ["onesize"]}}

    shown = agent_product(one_size, None)

    assert "sizes" not in shown
    assert "price" not in shown
    assert "image_url" not in shown
