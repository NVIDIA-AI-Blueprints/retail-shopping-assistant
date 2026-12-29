# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from src.conversations import Conversation, Conversations, Request
from src.errors import PoppyError

OWNER = ("https://agent.example/agent.json", "user-1")
OTHER_USER = ("https://agent.example/agent.json", "user-2")
START = "/poppy/conversations"
HI = {"author": {"type": "agent"}, "text": "hi"}


def _body(request_id: str, message: dict = HI) -> dict:
    return {"id": request_id, "message": message}


def _messages_path(conversation: Conversation) -> str:
    return f"{START}/{conversation.id}/messages"


async def _echo(conversation: Conversation, request: Request) -> None:
    conversation.reply(f"echo: {request.message['text']}")


def run(coro):
    return asyncio.run(coro)


def _error(exc: pytest.ExceptionInfo) -> tuple[int, str]:
    return exc.value.status, exc.value.error


def test_start_records_the_message_and_the_reply():
    async def go():
        store = Conversations(_echo)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        assert conversation.working
        read = await store.read(conversation, None, wait=5)
        while read["working"]:
            more = await store.read(conversation, read["cursor"], wait=5)
            read = {**more, "events": read["events"] + more["events"]}
        return conversation, read

    conversation, read = run(go())
    assert read["conversation_id"] == conversation.id
    assert [e["type"] for e in read["events"]] == ["message", "message"]
    sent, reply = (e["message"] for e in read["events"])
    assert sent == {**HI, "id": "r1", "role": "user"}
    assert reply["role"] == "company"
    assert reply["author"] == {"type": "agent"}
    assert reply["text"] == "echo: hi"
    assert reply["as_of_request"] == "r1"
    assert read["working"] is False
    assert (read["handoff"], read["responder"], read["closed"]) == ("none", "agent", False)
    for event in read["events"]:
        assert event["id"] and event["created_at"].endswith("Z")


def test_ids_use_the_url_safe_alphabet():
    async def go():
        store = Conversations(_echo)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        return conversation, await store.read(conversation, None, wait=5)

    conversation, read = run(go())
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
    for value in [conversation.id] + [e["id"] for e in read["events"]]:
        assert set(value) <= allowed and 1 <= len(value) <= 256


def test_messages_are_acted_on_in_the_order_accepted():
    order: list[str] = []

    async def slow_first(conversation: Conversation, request: Request) -> None:
        if request.id == "r1":
            await asyncio.sleep(0.05)
        order.append(request.id)
        conversation.reply(request.id)

    async def go():
        store = Conversations(slow_first)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        path = _messages_path(conversation)
        store.submit(OWNER, conversation.id, path, "r2", _body("r2"), Request("message", "r2", HI))
        while conversation.working:
            await store.read(conversation, conversation.events[-1]["id"], wait=1)

    run(go())
    assert order == ["r1", "r2"]


def test_conversations_run_independently():
    async def go():
        gate = asyncio.Event()

        async def handler(conversation: Conversation, request: Request) -> None:
            if request.id == "a":
                await gate.wait()
            conversation.reply("done")

        store = Conversations(handler)
        first = store.start(OWNER, START, "a", _body("a"), HI)
        second = store.start(OWNER, START, "b", _body("b"), HI)
        read = await store.read(second, second.events[-1]["id"], wait=2)
        still_working = first.working
        gate.set()
        return still_working, read

    first_still_working, read = run(go())
    assert first_still_working
    assert read["events"][0]["message"]["text"] == "done"
    assert read["working"] is False


def test_exact_retry_returns_the_same_conversation_and_does_not_act_again():
    calls: list[str] = []

    async def count(conversation: Conversation, request: Request) -> None:
        calls.append(request.id)

    async def go():
        store = Conversations(count)
        first = store.start(OWNER, START, "r1", _body("r1"), HI)
        again = store.start(OWNER, START, "r1", _body("r1"), HI)
        await asyncio.sleep(0)
        path = _messages_path(first)
        request = Request("message", "r2", HI)
        store.submit(OWNER, first.id, path, "r2", _body("r2"), request)
        store.submit(OWNER, first.id, path, "r2", _body("r2"), request)
        await asyncio.sleep(0.01)
        return first, again

    first, again = run(go())
    assert again is first
    assert calls == ["r1", "r2"]
    assert len(first.events) == 2


@pytest.mark.parametrize(
    "path, body",
    [
        (START, _body("r1", {"author": {"type": "agent"}, "text": "different"})),
        ("/poppy/conversations/x/messages", _body("r1")),
    ],
)
def test_reused_request_id_with_another_path_or_body_conflicts(path, body):
    async def go():
        store = Conversations(_echo)
        store.start(OWNER, START, "r1", _body("r1"), HI)
        with pytest.raises(PoppyError) as exc:
            store.start(OWNER, path, "r1", body, body["message"])
        return _error(exc)

    assert run(go()) == (409, "request_id_conflict")


def test_request_ids_are_per_user():
    async def go():
        store = Conversations(_echo)
        mine = store.start(OWNER, START, "r1", _body("r1"), HI)
        theirs = store.start(OTHER_USER, START, "r1", _body("r1"), HI)
        return mine, theirs

    mine, theirs = run(go())
    assert mine is not theirs


def test_another_owner_gets_conversation_not_found():
    async def go():
        store = Conversations(_echo)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        with pytest.raises(PoppyError) as exc:
            store.get(OTHER_USER, conversation.id)
        return _error(exc)

    assert run(go()) == (404, "conversation_not_found")


def test_unknown_conversation_gets_conversation_not_found():
    async def go():
        with pytest.raises(PoppyError) as exc:
            Conversations(_echo).get(OWNER, "cnv_nope")
        return _error(exc)

    assert run(go()) == (404, "conversation_not_found")


def test_cursor_from_another_conversation_is_invalid():
    async def go():
        store = Conversations(_echo)
        first = store.start(OWNER, START, "a", _body("a"), HI)
        second = store.start(OWNER, START, "b", _body("b"), HI)
        with pytest.raises(PoppyError) as exc:
            await store.read(second, first.events[0]["id"], wait=0)
        return _error(exc)

    assert run(go()) == (400, "invalid_cursor")


def test_read_without_wait_returns_at_once_with_empty_events():
    async def never(conversation: Conversation, request: Request) -> None:
        await asyncio.Event().wait()

    async def go():
        store = Conversations(never)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        return await store.read(conversation, conversation.events[-1]["id"], wait=None)

    read = run(go())
    assert read["events"] == []
    assert read["cursor"] is not None
    assert read["working"] is True


def test_wait_is_capped():
    async def never(conversation: Conversation, request: Request) -> None:
        await asyncio.Event().wait()

    async def go():
        store = Conversations(never, max_wait_s=0.05)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        loop = asyncio.get_running_loop()
        began = loop.time()
        read = await store.read(conversation, conversation.events[-1]["id"], wait=30)
        return read, loop.time() - began

    read, elapsed = run(go())
    assert read["events"] == []
    assert elapsed < 1


def test_wait_returns_when_working_ends_without_a_reply():
    async def silent(conversation: Conversation, request: Request) -> None:
        await asyncio.sleep(0.02)

    async def go():
        store = Conversations(silent)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        return await store.read(conversation, conversation.events[-1]["id"], wait=5)

    read = run(go())
    assert read["events"] == []
    assert read["working"] is False


def test_reads_are_paged():
    async def go():
        store = Conversations(_echo, page_size=1)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        await asyncio.sleep(0.01)
        first = await store.read(conversation, None, wait=0)
        second = await store.read(conversation, first["cursor"], wait=0)
        return first, second

    first, second = run(go())
    assert len(first["events"]) == 1 and first["has_more"] is True
    assert len(second["events"]) == 1 and second["has_more"] is False


def test_a_failing_handler_does_not_block_later_messages():
    async def flaky(conversation: Conversation, request: Request) -> None:
        if request.id == "r1":
            raise RuntimeError("boom")
        conversation.reply("ok")

    async def go():
        store = Conversations(flaky)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        path = _messages_path(conversation)
        store.submit(OWNER, conversation.id, path, "r2", _body("r2"), Request("message", "r2", HI))
        while conversation.working:
            await asyncio.sleep(0.01)
        return conversation

    conversation = run(go())
    assert conversation.events[-1]["message"]["text"] == "ok"


def test_state_change_adds_a_state_event():
    async def go():
        store = Conversations(_echo)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        conversation.set_state(handoff="pending")
        conversation.set_state(handoff="pending")
        return conversation

    conversation = run(go())
    states = [e for e in conversation.events if e["type"] == "state"]
    assert len(states) == 1
    assert {k: states[0][k] for k in ("handoff", "responder", "closed")} == {
        "handoff": "pending",
        "responder": "agent",
        "closed": False,
    }


def test_close_drops_pending_requests_and_refuses_more():
    async def never(conversation: Conversation, request: Request) -> None:
        await asyncio.sleep(0.05)
        conversation.reply("too late")

    async def go():
        store = Conversations(never)
        conversation = store.start(OWNER, START, "r1", _body("r1"), HI)
        path = _messages_path(conversation)
        store.submit(OWNER, conversation.id, path, "r2", _body("r2"), Request("message", "r2", HI))
        close_path = f"{START}/{conversation.id}/close"
        store.close(OWNER, conversation.id, close_path, "c1", {"id": "c1"})
        again = store.close(OWNER, conversation.id, close_path, "c2", {"id": "c2"})
        with pytest.raises(PoppyError) as exc:
            store.submit(
                OWNER, conversation.id, path, "r3", _body("r3"), Request("message", "r3", HI)
            )
        await asyncio.sleep(0.1)
        return conversation, again, _error(exc)

    conversation, again, error = run(go())
    assert again is conversation
    assert error == (409, "conversation_closed")
    assert conversation.closed and not conversation.working
    assert [e["type"] for e in conversation.events] == ["message", "message", "state"]
    assert conversation.events[-1]["closed"] is True


def test_idle_conversations_are_dropped_with_their_request_ids():
    now = [0.0]

    async def go():
        store = Conversations(_echo, idle_ttl_s=10, clock=lambda: now[0])
        old = store.start(OWNER, START, "r1", _body("r1"), HI)
        now[0] = 11
        with pytest.raises(PoppyError) as exc:
            store.get(OWNER, old.id)
        fresh = store.start(OWNER, START, "r1", _body("r1"), HI)
        return old, fresh, _error(exc)

    old, fresh, error = run(go())
    assert error == (404, "conversation_not_found")
    assert fresh is not old


def test_the_oldest_conversation_is_dropped_at_the_limit():
    async def go():
        store = Conversations(_echo, max_conversations=2)
        first = store.start(OWNER, START, "a", _body("a"), HI)
        store.start(OWNER, START, "b", _body("b"), HI)
        store.start(OWNER, START, "c", _body("c"), HI)
        with pytest.raises(PoppyError) as exc:
            store.get(OWNER, first.id)
        return _error(exc)

    assert run(go()) == (404, "conversation_not_found")


def test_a_direct_conversation_waits_for_its_parents_turn():
    async def go():
        running: list[str] = []
        overlaps: list[tuple[str, ...]] = []
        release = asyncio.Event()

        async def slow(conversation: Conversation, request: Request) -> None:
            running.append(request.id)
            if len(running) > 1:
                overlaps.append(tuple(running))
            if request.id == "parent-turn":
                await release.wait()
            conversation.reply(f"done: {request.id}")
            running.remove(request.id)

        store = Conversations(slow)
        parent = store.start(OWNER, START, "parent-turn", _body("parent-turn"), HI)
        await asyncio.sleep(0)
        direct = store.start(
            OWNER, START, "direct-turn", _body("direct-turn"), HI, parent_id=parent.id
        )
        await asyncio.sleep(0.05)
        assert direct.working and not any(
            e["type"] == "message" and e["message"]["role"] == "company" for e in direct.events
        )
        release.set()
        while parent.working or direct.working:
            await asyncio.sleep(0.01)
        return overlaps, direct

    overlaps, direct = run(go())
    assert overlaps == []
    assert direct.events[-1]["message"]["text"] == "done: direct-turn"
