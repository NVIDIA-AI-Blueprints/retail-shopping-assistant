# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request budgets per caller and for the whole store, over a sliding minute.

Held in memory, so they hold for one gateway process: the deployment this
gateway is written for. More than one replica needs a shared store instead.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request
from fastapi.responses import JSONResponse, Response

WINDOW_S = 60.0
#: Past this many callers tracked at once, idle ones are forgotten.
MAX_TRACKED = 10_000


class Budget:
    """At most `per_minute` requests per key in any 60 seconds."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._per_minute = per_minute
        self._clock = clock
        self._seen: dict[str, deque[float]] = {}

    def wait(self, key: str) -> float:
        """0 and the request counts, or the seconds until it would be allowed."""
        now = self._clock()
        seen = self._seen.get(key)
        if seen is None:
            if len(self._seen) >= MAX_TRACKED:
                self._forget_idle(now)
            seen = self._seen[key] = deque()
        while seen and seen[0] <= now - WINDOW_S:
            seen.popleft()
        if len(seen) >= self._per_minute:
            return seen[0] + WINDOW_S - now
        seen.append(now)
        return 0.0

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, seen in self._seen.items() if not seen or seen[-1] <= now - WINDOW_S]:
            del self._seen[key]


class RateLimits:
    """Every request but `/health` counts against its caller's budget; a
    message to the store's assistant, which runs the model, also counts
    against a smaller per-caller budget and a store-wide one."""

    def __init__(
        self,
        *,
        per_caller: int,
        chat_per_caller: int,
        chat_total: int,
        client_ip_header: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._requests = Budget(per_caller, clock)
        self._chat = Budget(chat_per_caller, clock)
        self._chat_total = Budget(chat_total, clock)
        self._client_ip_header = client_ip_header

    async def __call__(self, request: Request, call_next) -> Response:
        if request.url.path == "/health":
            return await call_next(request)
        caller = self.caller(request)
        wait = self._requests.wait(caller)
        if not wait and _is_chat(request):
            wait = self._chat.wait(caller) or self._chat_total.wait("store")
        if wait:
            return _too_many(wait)
        return await call_next(request)

    def caller(self, request: Request) -> str:
        """The shopper a Poppy Session names, else the client's address.

        A personal agent serves many shoppers from a few addresses, so an
        address alone would make its shoppers share one budget. The Session
        is read, not verified, here: it only picks the budget. A forged one
        gains a fresh per-caller budget but not more of the store-wide one.
        """
        claims = _unverified_claims(request.headers.get("poppy-session", ""))
        if claims.get("iss") and claims.get("sub"):
            return f"poppy:{claims['iss']}:{claims['sub']}"
        address = request.headers.get(self._client_ip_header) if self._client_ip_header else None
        if not address and request.client:
            address = request.client.host
        return f"ip:{(address or 'unknown').strip()}"


def _is_chat(request: Request) -> bool:
    path = request.url.path.rstrip("/")
    return request.method == "POST" and (
        path == "/poppy/conversations" or path.endswith("/messages")
    )


def _unverified_claims(token: str) -> dict:
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    try:
        payload = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
        claims = json.loads(payload)
    except (binascii.Error, ValueError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _too_many(wait: float) -> JSONResponse:
    seconds = max(1, math.ceil(wait))
    return JSONResponse(
        {
            "error": "rate_limited",
            "error_description": f"Too many requests. Try again in {seconds} seconds.",
        },
        status_code=429,
        headers={"Retry-After": str(seconds)},
    )
