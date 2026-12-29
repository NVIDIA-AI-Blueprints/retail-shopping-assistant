# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Poppy conversation routes (Poppy 1.0, sections 8.2 to 8.12) and how a message
becomes a shopper turn."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from . import trace
from .conversations import Conversation, Conversations, Handler
from .conversations import Request as PoppyRequest
from .errors import PoppyError
from .identity import Identities
from .session import URL_SAFE_ID, Session, require_session
from .shop import Shop, ShopUnavailable

log = logging.getLogger("poppy.api")

ENDPOINT = "/poppy/conversations"
MESSAGE_CONTENT = ("text", "data", "context", "extensions")
UNAVAILABLE = "Sorry, the store's shopping assistant is unavailable right now. Please try again."
NO_PERSON = (
    "No one from the store is available to join this conversation. "
    "The shopping assistant can keep helping here."
)

router = APIRouter(prefix=ENDPOINT)


def shopper_turns(shop: Shop, identities: Identities) -> Handler:
    """Acts on each accepted message by sending its text to the orchestrator."""

    async def handle(conversation: Conversation, request: PoppyRequest) -> None:
        if request.kind == "handoff":
            _no_person(conversation)
            return
        if request.kind != "message":
            return
        text = _turn_text(request.message or {})
        if text is None:
            return
        ids = identities.for_turn(conversation.owner, conversation.history_id, request.id)
        try:
            reply = await shop.turn(ids, text)
        except ShopUnavailable:
            conversation.reply(UNAVAILABLE)
            return
        data = {"products": reply.products} if reply.products else None
        conversation.reply(reply.text or (None if data else UNAVAILABLE), data)

    return handle


def _no_person(conversation: Conversation) -> None:
    """This store has no staff on Poppy: look, find no one, and say so (spec 8.9).

    The search ends while the request is acted on, so a later cancel finds
    nothing pending and changes nothing.
    """
    if conversation.handoff == "pending" or conversation.responder == "human":
        return
    conversation.set_state(handoff="pending")
    conversation.set_state(handoff="none")
    conversation.reply(NO_PERSON)


def _turn_text(message: dict[str, Any]) -> str | None:
    """The shopper's request as one query. A context-only message is recorded, not sent."""
    parts = []
    if isinstance(message.get("text"), str) and message["text"].strip():
        parts.append(message["text"].strip())
    if message.get("data"):
        parts.append("Details: " + json.dumps(message["data"], ensure_ascii=False))
    return "\n\n".join(parts) or None


def _conversations(request: Request) -> Conversations:
    return request.app.state.conversations


async def _body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        raise PoppyError(400, "invalid_request", "body must be JSON") from None
    if not isinstance(body, dict):
        raise PoppyError(400, "invalid_request", "body must be a JSON object")
    request_id = body.get("id")
    if not isinstance(request_id, str) or not URL_SAFE_ID.match(request_id):
        raise PoppyError(400, "invalid_request", "id must be 1-256 URL-safe characters")
    return body


def _message(body: dict[str, Any]) -> dict[str, Any]:
    message = body.get("message")
    if not isinstance(message, dict):
        raise PoppyError(400, "invalid_request", "message must be an object")
    author = message.get("author")
    if not isinstance(author, dict) or not isinstance(author.get("type"), str):
        raise PoppyError(400, "invalid_request", "message.author.type is required")
    if not any(message.get(name) is not None for name in MESSAGE_CONTENT):
        raise PoppyError(400, "invalid_request", "message needs text, data, context or extensions")
    if "text" in message and not isinstance(message["text"], str):
        raise PoppyError(400, "invalid_request", "message.text must be a string")
    for name in ("data", "context", "extensions"):
        if name in message and not isinstance(message[name], dict):
            raise PoppyError(400, "invalid_request", f"message.{name} must be an object")
    return message


def _cursor(request: Request) -> str | None:
    cursor = request.query_params.get("cursor")
    if cursor is not None and not URL_SAFE_ID.match(cursor):
        raise PoppyError(400, "invalid_cursor")
    return cursor


def _wait(request: Request) -> int | None:
    wait = request.query_params.get("wait")
    if wait is None:
        return None
    if not wait.isdigit():
        raise PoppyError(400, "invalid_request", "wait must be a whole number of seconds")
    return int(wait)


async def _accepted(
    request: Request, conversation: Conversation, status: int, wait: int | None, cursor: str | None
) -> JSONResponse:
    """`conversation_id` only, or a read of the events when `wait` is given (spec 8.3)."""
    trace.note(request, conversation=conversation.id)
    if wait is None:
        return JSONResponse({"conversation_id": conversation.id}, status_code=status)
    read = await _conversations(request).read(conversation, cursor, wait)
    _note_events(request, read)
    return JSONResponse(read, status_code=status)


def _note_events(request: Request, read: dict) -> None:
    """Event types only, never their text: enough to see a reply arrive."""
    kinds = [e.get("type") for e in read.get("events", [])]
    trace.note(request, events=",".join(kinds) or "none", working=read.get("working"))


@router.post("")
async def start(request: Request, session: Session = Depends(require_session)) -> JSONResponse:
    wait, cursor = _wait(request), _cursor(request)
    body = await _body(request)
    parent_id = body.get("parent_conversation_id")
    if parent_id is not None and not (isinstance(parent_id, str) and URL_SAFE_ID.match(parent_id)):
        raise PoppyError(400, "invalid_request", "parent_conversation_id must be a Conversation ID")
    conversations = _conversations(request)
    if "user_requested_event_id" in body:
        _no_user_requested(conversations, session, parent_id)
    conversation = conversations.start(
        session.owner, request.url.path, body["id"], body, _message(body), parent_id=parent_id
    )
    return await _accepted(request, conversation, 201, wait, cursor)


def _no_user_requested(conversations: Conversations, session: Session, parent_id: Any) -> None:
    """This store never asks for the shopper (no `user_requested` events), so an
    acceptance names no such event (spec 8.10). The parent is checked first."""
    if parent_id is None:
        raise PoppyError(400, "invalid_request", "user_requested_event_id needs a parent")
    conversations.get(session.owner, parent_id)
    raise PoppyError(400, "invalid_request", "the parent has no such user_requested event")


@router.post("/{conversation_id}/messages")
async def send(
    conversation_id: str, request: Request, session: Session = Depends(require_session)
) -> JSONResponse:
    wait, cursor = _wait(request), _cursor(request)
    body = await _body(request)
    message = _message(body)
    conversation = _conversations(request).submit(
        session.owner,
        conversation_id,
        request.url.path,
        body["id"],
        body,
        PoppyRequest("message", body["id"], message),
    )
    return await _accepted(request, conversation, 202, wait, cursor)


@router.post("/{conversation_id}/handoff")
async def handoff(
    conversation_id: str, request: Request, session: Session = Depends(require_session)
) -> JSONResponse:
    return await _in_order(conversation_id, request, session, "handoff")


@router.post("/{conversation_id}/handoff/cancel")
async def handoff_cancel(
    conversation_id: str, request: Request, session: Session = Depends(require_session)
) -> JSONResponse:
    return await _in_order(conversation_id, request, session, "handoff_cancel")


@router.post("/{conversation_id}/close")
async def close(
    conversation_id: str, request: Request, session: Session = Depends(require_session)
) -> JSONResponse:
    wait, cursor = _wait(request), _cursor(request)
    body = await _body(request)
    conversation = _conversations(request).close(
        session.owner, conversation_id, request.url.path, body["id"], body
    )
    return await _accepted(request, conversation, 202, wait, cursor)


async def _in_order(
    conversation_id: str, request: Request, session: Session, kind: str
) -> JSONResponse:
    wait, cursor = _wait(request), _cursor(request)
    body = await _body(request)
    conversation = _conversations(request).submit(
        session.owner,
        conversation_id,
        request.url.path,
        body["id"],
        body,
        PoppyRequest(kind, body["id"]),
    )
    return await _accepted(request, conversation, 202, wait, cursor)


@router.get("/{conversation_id}/events")
async def events(
    conversation_id: str, request: Request, session: Session = Depends(require_session)
) -> dict:
    wait, cursor = _wait(request), _cursor(request)
    conversations = _conversations(request)
    trace.note(request, conversation=conversation_id)
    read = await conversations.read(conversations.get(session.owner, conversation_id), cursor, wait)
    _note_events(request, read)
    return read
