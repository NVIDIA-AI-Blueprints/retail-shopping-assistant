# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One log line per protocol exchange: which agent, which door, what it did, and how it ended.

The handlers note what they learn on `request.state`; the middleware writes the line once
the response is ready, so a refusal, an error and a success are all recorded the same way.
Never written: Session JWTs, cart tokens, idempotency keys, message text. A shopper appears
only as a short hash of the agent's user ID, enough to follow one shopper through a run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from fastapi import Request
from fastapi.responses import Response

log = logging.getLogger("poppy.trace")

#: Tool arguments that are credentials or retry handles, not what the agent asked for.
SECRET_ARGUMENTS = frozenset({"cart_token", "idempotency_key"})
MAX_ARGUMENTS_CHARS = 200


def enable() -> None:
    """INFO lines to the container log; the rest of the gateway logs warnings only."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def note(request: Request, **fields: Any) -> None:
    trace = getattr(request.state, "trace", None)
    if trace is None:
        trace = request.state.trace = {}
    trace.update({k: v for k, v in fields.items() if v is not None})


def shopper(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()[:8]


def arguments(args: Any) -> str | None:
    if not isinstance(args, dict) or not args:
        return None
    shown = {k: ("***" if k in SECRET_ARGUMENTS else v) for k, v in args.items()}
    text = json.dumps(shown, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= MAX_ARGUMENTS_CHARS else text[: MAX_ARGUMENTS_CHARS - 1] + "…"


def door(path: str) -> str | None:
    if path == "/.well-known/poppy.json":
        return "discovery"
    if path == "/mcp":
        return "mcp"
    if path.startswith("/poppy/conversations"):
        return "conversation"
    if path.startswith("/cart/"):
        return "checkout"
    return None


def conversation_action(method: str, path: str) -> str:
    tail = path.removeprefix("/poppy/conversations").strip("/").split("/")[1:]
    if method == "GET":
        return "events"
    if not tail:
        return "start"
    return "_".join(tail)


async def middleware(request: Request, call_next) -> Response:
    which = door(request.url.path)
    if which is None:
        return await call_next(request)
    started = time.monotonic()
    response = await call_next(request)
    trace = getattr(request.state, "trace", {})
    action = trace.pop("action", None)
    if action is None and which == "conversation":
        action = conversation_action(request.method, request.url.path)
    outcome = trace.pop("outcome", None)
    if outcome is None:
        outcome = (
            "rate_limited"
            if response.status_code == 429
            else ("ok" if response.status_code < 400 else f"http_{response.status_code}")
        )
    fields = {
        "door": which,
        "action": action or request.method,
        **trace,
        "status": response.status_code,
        "outcome": outcome,
        "ms": round((time.monotonic() - started) * 1000),
    }
    log.info(" ".join(f"{k}={_value(v)}" for k, v in fields.items()))
    return response


def _value(value: Any) -> str:
    """logfmt: quoted only when a space or quote would split or confuse the line."""
    text = str(value)
    return json.dumps(text, ensure_ascii=False) if any(c in text for c in ' "=') else text
