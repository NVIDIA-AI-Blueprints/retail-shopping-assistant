# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Poppy conversations held by the gateway (Poppy 1.0, sections 8.2 to 8.7, 8.10 and 8.12).

Each conversation keeps its ordered event list, its state (`working`, `handoff`,
`responder`, `closed`) and the request IDs it accepted. The transcript the
shopping agent remembers, and the cart, stay in the memory service.

State lives in this process only: run one gateway process, and expect a restart
to forget open Poppy conversations. Idle conversations are dropped after a while.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .errors import PoppyError

log = logging.getLogger("poppy.conversations")

Owner = tuple[str, str]

IDLE_TTL_S = 24 * 3600
MAX_CONVERSATIONS = 10_000
MAX_WAIT_S = 30
PAGE_SIZE = 100


@dataclass(frozen=True)
class Request:
    """A request acted on in the order it was accepted: a message, handoff or handoff cancel."""

    kind: str
    id: str
    message: dict[str, Any] | None = None


Handler = Callable[["Conversation", Request], Awaitable[None]]


@dataclass(frozen=True)
class _Accepted:
    path: str
    body: str
    conversation_id: str


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(eq=False)
class Conversation:
    id: str
    owner: Owner
    #: Set on a Direct Conversation: the conversation it was opened from (spec 8.10).
    parent_id: str | None = None
    #: The Direct Conversation open from this one, if any.
    direct_id: str | None = None
    handoff: str = "none"
    responder: str = "agent"
    closed: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    request_ids: set[str] = field(default_factory=set)
    _positions: dict[str, int] = field(default_factory=dict)
    _pending: deque[Request] = field(default_factory=deque)
    _current: Request | None = None
    _worker: asyncio.Task | None = None
    _changed: asyncio.Event = field(default_factory=asyncio.Event)
    #: Held while a request is acted on. The shopping agent refuses overlapping
    #: turns on one history, so a Direct Conversation takes its parent's.
    _turn: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def history_id(self) -> str:
        """The conversation whose history the shopping agent keeps: a Direct
        Conversation continues its parent's, so the shopper needn't repeat it."""
        return self.parent_id or self.id

    @property
    def working(self) -> bool:
        """True from acceptance until every accepted request has been acted on (spec 8.7)."""
        return not self.closed and (self._current is not None or bool(self._pending))

    def reply(self, text: str | None = None, data: dict[str, Any] | None = None) -> None:
        """Record a message from the shopping agent, unless the conversation has closed."""
        if self.closed:
            return
        message: dict[str, Any] = {
            "id": _new_id("msg"),
            "role": "company",
            "author": {"type": "agent"},
        }
        if self._current is not None:
            message["as_of_request"] = self._current.id
        if text:
            message["text"] = text
        if data:
            message["data"] = data
        self._add("message", message=message)

    def set_state(self, *, handoff: str | None = None, responder: str | None = None) -> None:
        """Change `handoff` or `responder` and record a `state` event if either changed."""
        before = (self.handoff, self.responder)
        self.handoff = handoff or self.handoff
        self.responder = responder or self.responder
        if (self.handoff, self.responder) != before:
            self._add_state()

    def _add(self, type_: str, **fields: Any) -> None:
        event = {"id": _new_id("evt"), "type": type_, "created_at": _now(), **fields}
        self._positions[event["id"]] = len(self.events)
        self.events.append(event)
        self._notify()

    def _add_state(self) -> None:
        self._add("state", handoff=self.handoff, responder=self.responder, closed=self.closed)

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _snapshot(self, events: list[dict[str, Any]], cursor: str | None, has_more: bool) -> dict:
        return {
            "conversation_id": self.id,
            "events": events,
            "cursor": events[-1]["id"] if events else cursor,
            "has_more": has_more,
            "working": self.working,
            "handoff": self.handoff,
            "responder": self.responder,
            "closed": self.closed,
        }


class Conversations:
    """The gateway's Poppy conversations, keyed by Conversation ID and checked against owner."""

    def __init__(
        self,
        handler: Handler,
        *,
        idle_ttl_s: float = IDLE_TTL_S,
        max_conversations: int = MAX_CONVERSATIONS,
        max_wait_s: float = MAX_WAIT_S,
        page_size: int = PAGE_SIZE,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._handler = handler
        self._idle_ttl_s = idle_ttl_s
        self._max_conversations = max_conversations
        self._max_wait_s = max_wait_s
        self._page_size = page_size
        self._clock = clock
        self._items: OrderedDict[str, tuple[Conversation, float]] = OrderedDict()
        self._accepted: dict[tuple[Owner, str], _Accepted] = {}

    def start(
        self,
        owner: Owner,
        path: str,
        request_id: str,
        body: dict[str, Any],
        message: dict,
        *,
        parent_id: str | None = None,
    ) -> Conversation:
        """Start a conversation with its first message, or return it on a retry (spec 8.3).

        With `parent_id`, a Direct Conversation opened from that one (spec 8.10).
        """
        replayed = self._replay(owner, path, request_id, body)
        if replayed is not None:
            return replayed
        parent = self._open_parent(owner, parent_id) if parent_id is not None else None
        self._evict()
        conversation = Conversation(id=_new_id("cnv"), owner=owner, parent_id=parent_id)
        self._items[conversation.id] = (conversation, self._clock())
        if parent is not None:
            parent.direct_id = conversation.id
            parent._add("direct_opened", conversation_id=conversation.id)
        self._accept(conversation, path, request_id, body, Request("message", request_id, message))
        return conversation

    def _open_parent(self, owner: Owner, parent_id: str) -> Conversation:
        parent = self.get(owner, parent_id)
        if parent.parent_id is not None:
            raise PoppyError(400, "invalid_request", "the parent is a Direct Conversation")
        if parent.closed:
            raise PoppyError(409, "conversation_closed")
        if parent.direct_id is not None:
            raise PoppyError(409, "direct_conversation_open", conversation_id=parent.direct_id)
        return parent

    def submit(
        self,
        owner: Owner,
        conversation_id: str,
        path: str,
        request_id: str,
        body: dict[str, Any],
        request: Request,
    ) -> Conversation:
        """Accept a message, handoff or handoff cancel, to act on in order (spec 8.3)."""
        replayed = self._replay(owner, path, request_id, body)
        if replayed is not None:
            return replayed
        conversation = self.get(owner, conversation_id)
        if conversation.closed:
            raise PoppyError(409, "conversation_closed")
        if conversation.direct_id is not None:
            raise PoppyError(
                409, "direct_conversation_open", conversation_id=conversation.direct_id
            )
        self._accept(conversation, path, request_id, body, request)
        return conversation

    def close(
        self, owner: Owner, conversation_id: str, path: str, request_id: str, body: dict[str, Any]
    ) -> Conversation:
        """Close at once, dropping requests not yet acted on (spec 8.12)."""
        replayed = self._replay(owner, path, request_id, body)
        if replayed is not None:
            return replayed
        conversation = self.get(owner, conversation_id)
        self._remember(conversation, path, request_id, body)
        self._close(conversation)
        return conversation

    def _close(self, conversation: Conversation) -> None:
        """Closing a parent closes its open Direct Conversation too (spec 8.10)."""
        if conversation.closed:
            return
        if conversation.direct_id is not None:
            direct = self._items.get(conversation.direct_id)
            if direct is not None:
                self._close(direct[0])
        conversation._pending.clear()
        conversation.closed = True
        conversation.handoff = "none"
        conversation._add_state()
        self._detach(conversation)

    def _detach(self, conversation: Conversation) -> None:
        """A Direct Conversation that closes or goes frees its parent for messages again."""
        parent = self._items.get(conversation.parent_id) if conversation.parent_id else None
        if parent is not None and parent[0].direct_id == conversation.id:
            parent[0].direct_id = None
            parent[0]._add("direct_closed", conversation_id=conversation.id)

    def get(self, owner: Owner, conversation_id: str) -> Conversation:
        """The owner's conversation; any other gets `conversation_not_found` (spec 8.2)."""
        self._evict()
        item = self._items.get(conversation_id)
        if item is None or item[0].owner != owner:
            raise PoppyError(404, "conversation_not_found")
        self._items[conversation_id] = (item[0], self._clock())
        self._items.move_to_end(conversation_id)
        return item[0]

    async def read(self, conversation: Conversation, cursor: str | None, wait: int | None) -> dict:
        """Events after `cursor`, held up to `wait` seconds for something to happen (spec 8.5)."""
        start = 0
        if cursor is not None:
            if cursor not in conversation._positions:
                raise PoppyError(400, "invalid_cursor")
            start = conversation._positions[cursor] + 1
        deadline = asyncio.get_running_loop().time() + min(wait or 0, self._max_wait_s)
        was_working = conversation.working
        while True:
            changed = conversation._changed
            events = conversation.events[start : start + self._page_size]
            has_more = len(conversation.events) > start + len(events)
            remaining = deadline - asyncio.get_running_loop().time()
            if events or remaining <= 0 or (was_working and not conversation.working):
                return conversation._snapshot(events, cursor, has_more)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(changed.wait(), remaining)

    def _replay(
        self, owner: Owner, path: str, request_id: str, body: dict[str, Any]
    ) -> Conversation | None:
        accepted = self._accepted.get((owner, request_id))
        if accepted is None:
            return None
        if accepted.path != path or accepted.body != _canonical(body):
            raise PoppyError(409, "request_id_conflict")
        return self.get(owner, accepted.conversation_id)

    def _remember(
        self, conversation: Conversation, path: str, request_id: str, body: dict[str, Any]
    ) -> None:
        self._accepted[(conversation.owner, request_id)] = _Accepted(
            path, _canonical(body), conversation.id
        )
        conversation.request_ids.add(request_id)

    def _accept(
        self,
        conversation: Conversation,
        path: str,
        request_id: str,
        body: dict[str, Any],
        request: Request,
    ) -> None:
        self._remember(conversation, path, request_id, body)
        if request.message is not None:
            message = {**request.message, "id": request_id, "role": "user"}
            conversation._add("message", message=message)
        conversation._pending.append(request)
        conversation._notify()
        if conversation._worker is None or conversation._worker.done():
            conversation._worker = asyncio.create_task(self._work(conversation))

    def _turn_lock(self, conversation: Conversation) -> asyncio.Lock:
        """The lock of the history this conversation's turns go to."""
        parent = self._items.get(conversation.parent_id) if conversation.parent_id else None
        return parent[0]._turn if parent is not None else conversation._turn

    async def _work(self, conversation: Conversation) -> None:
        while conversation._pending and not conversation.closed:
            conversation._current = conversation._pending.popleft()
            try:
                async with self._turn_lock(conversation):
                    if not conversation.closed:
                        await self._handler(conversation, conversation._current)
            except Exception:
                log.exception("request %s failed", conversation._current.id)
            finally:
                conversation._current = None
                conversation._notify()

    def _evict(self) -> None:
        now = self._clock()
        while self._items:
            conversation_id, (conversation, last_used) = next(iter(self._items.items()))
            idle = now - last_used >= self._idle_ttl_s
            if not idle and len(self._items) < self._max_conversations:
                return
            del self._items[conversation_id]
            self._detach(conversation)
            for request_id in conversation.request_ids:
                self._accepted.pop((conversation.owner, request_id), None)
            if conversation._worker is not None:
                conversation._worker.cancel()


def _canonical(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"))
