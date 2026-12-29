# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who a gateway request shops for, as orchestrator handles and cart keys.

The orchestrator scopes a turn by caller-held `conversation_id` and `cart_id`
handles, and nginx exposes `/api/cart` to anyone holding a `cart_id`. So the
handles are keyed hashes of a verified owner: stable for one shopper, and not
computable by anyone who does not hold POPPY_ID_SECRET.

A shopper is either a verified Poppy Session owner (agent `client_id` and
User ID) or the holder of a cart token the gateway issued to an agent that
does not speak Poppy.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
from dataclasses import dataclass

from shared.commerce_tools import cart_user_id_for

MIN_SECRET_BYTES = 32
#: Shorter keys are too likely to be shared by two shoppers to name a cart.
MIN_CART_START_KEY_CHARS = 16
_CART_TOKEN = re.compile(r"^[A-Za-z0-9_-]{43}$")


@dataclass(frozen=True)
class TurnIds:
    user_id: int
    conversation_id: str
    cart_id: str
    request_id: str


class Identities:
    def __init__(self, secret: str) -> None:
        if len(secret.encode()) < MIN_SECRET_BYTES:
            raise ValueError(f"POPPY_ID_SECRET must be at least {MIN_SECRET_BYTES} bytes")
        self._key = secret.encode()

    def for_turn(self, owner: tuple[str, str], conversation_id: str, request_id: str) -> TurnIds:
        """One cart per shopper; one orchestrator conversation per Poppy conversation."""
        client_id, user_id = owner
        return TurnIds(
            user_id=int(self._digest("user", client_id, user_id)[:12], 16),
            conversation_id="poppy-"
            + self._digest("conversation", client_id, user_id, conversation_id),
            cart_id=self._poppy_cart_id(owner),
            # Deterministic, so an exact Poppy retry replays the orchestrator's
            # stored answer instead of running the turn again.
            request_id="poppy-" + self._digest("request", client_id, user_id, request_id),
        )

    def poppy_cart(self, owner: tuple[str, str]) -> int:
        """The memory service's key for a Poppy shopper's cart, the one their chat uses."""
        return cart_user_id_for(self._poppy_cart_id(owner))

    def starting_cart_token(self, idempotency_key: str) -> str:
        """The token for a cart that a first add starts.

        Derived from the add's idempotency key, so a retry of a first add whose
        answer was lost reaches the same cart and replays it. A short key is
        refused with ValueError.
        """
        if len(idempotency_key) < MIN_CART_START_KEY_CHARS:
            raise ValueError("key too short to start a cart")
        digest = hmac.new(
            self._key, b"cart-start\x00" + idempotency_key.encode(), hashlib.sha256
        ).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    def token_cart(self, token: str) -> int:
        """The memory service's key for the cart a cart token holds."""
        if not _CART_TOKEN.fullmatch(token):
            raise ValueError("not a cart token")
        return cart_user_id_for("token-" + self._digest("cart-token", token))

    def _poppy_cart_id(self, owner: tuple[str, str]) -> str:
        client_id, user_id = owner
        return "poppy-" + self._digest("cart", client_id, user_id)

    def _digest(self, purpose: str, *parts: str) -> str:
        message = "\x00".join((purpose, *parts)).encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()[:40]
