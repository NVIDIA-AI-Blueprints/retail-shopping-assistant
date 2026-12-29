# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The only code that talks to the blueprint: one shopper turn on the orchestrator.

The request carries no `guardrails` field, so the deployment's own guardrail
setting applies, and never `cart`, `context` or `retrieved`: the orchestrator
reads those from its own services.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from .identity import TurnIds
from .products import agent_product

log = logging.getLogger("poppy.shop")


class ShopUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Reply:
    text: str
    products: list[dict[str, Any]] = field(default_factory=list)


class Shop:
    def __init__(
        self,
        client: httpx.AsyncClient,
        orchestrator_url: str,
        *,
        turn_timeout_s: float,
        image_base_url: str | None = None,
    ) -> None:
        self._client = client
        self._url = f"{orchestrator_url.rstrip('/')}/query/stream"
        self._turn_timeout_s = turn_timeout_s
        self._image_base_url = image_base_url.rstrip("/") if image_base_url else None

    async def turn(self, ids: TurnIds, text: str) -> Reply:
        body = {
            "user_id": ids.user_id,
            "query": text,
            "conversation_id": ids.conversation_id,
            "cart_id": ids.cart_id,
            "request_id": ids.request_id,
        }
        content: list[str] = []
        products: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(self._turn_timeout_s):
                async with self._client.stream(
                    "POST",
                    self._url,
                    json=body,
                    timeout=httpx.Timeout(self._turn_timeout_s, connect=5.0),
                ) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        raise ShopUnavailable(f"orchestrator returned HTTP {resp.status_code}")
                    async for line in resp.aiter_lines():
                        chunk = _chunk(line)
                        if chunk is None:
                            continue
                        kind, payload = chunk.get("type"), chunk.get("payload")
                        if kind == "error":
                            # The payload is an internal exception message; it stays in our log.
                            log.warning("orchestrator stream error: %s", payload)
                            raise ShopUnavailable("orchestrator reported an error")
                        if kind == "content" and isinstance(payload, str):
                            content.append(payload)
                        elif kind == "products" and isinstance(payload, list):
                            products = [
                                agent_product(p, self._image_base_url)
                                for p in payload
                                if isinstance(p, dict)
                            ]
        except TimeoutError:
            raise ShopUnavailable("orchestrator turn timed out") from None
        except httpx.HTTPError as exc:
            raise ShopUnavailable(f"orchestrator unreachable: {type(exc).__name__}") from None
        return Reply(text="".join(content).strip(), products=products)


def _chunk(line: str) -> dict | None:
    if not line.startswith("data: "):
        return None
    raw = line[len("data: ") :]
    if raw == "[DONE]":
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
