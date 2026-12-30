# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
from shared.commerce_tools import cart_user_id_for

from src.identity import Identities

OWNER = ("https://agent.example/agent.json", "usr_Q7c1vK")
ORCHESTRATOR_REQUEST_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")


@pytest.fixture
def ids() -> Identities:
    return Identities("s" * 32)


def test_one_cart_per_shopper_across_conversations(ids):
    first = ids.for_turn(OWNER, "cnv_1", "msg_1")
    second = ids.for_turn(OWNER, "cnv_2", "msg_2")

    assert first.cart_id == second.cart_id
    assert first.user_id == second.user_id
    assert first.conversation_id != second.conversation_id


def test_shoppers_do_not_share_carts(ids):
    other_user = ids.for_turn((OWNER[0], "usr_other"), "cnv_1", "msg_1")
    other_agent = ids.for_turn(("https://other.example/agent.json", OWNER[1]), "cnv_1", "msg_1")
    mine = ids.for_turn(OWNER, "cnv_1", "msg_1")

    assert len({mine.cart_id, other_user.cart_id, other_agent.cart_id}) == 3
    assert len({mine.conversation_id, other_user.conversation_id}) == 2


def test_same_poppy_request_gives_same_orchestrator_request(ids):
    assert ids.for_turn(OWNER, "cnv_1", "msg_1") == ids.for_turn(OWNER, "cnv_1", "msg_1")
    assert (
        ids.for_turn(OWNER, "cnv_1", "msg_1").request_id
        != ids.for_turn(OWNER, "cnv_1", "msg_2").request_id
    )


def test_handles_depend_on_the_secret(ids):
    assert (
        ids.for_turn(OWNER, "c", "m").cart_id
        != Identities("t" * 32).for_turn(OWNER, "c", "m").cart_id
    )


def test_handles_fit_the_orchestrator_contract(ids):
    turn = ids.for_turn(OWNER, "-starts-with-dash", "_" * 256)

    assert ORCHESTRATOR_REQUEST_ID.match(turn.request_id)
    assert len(turn.request_id) <= 128
    assert len(turn.conversation_id) <= 256
    assert 0 < turn.user_id < 2**63


def test_short_secret_is_refused():
    with pytest.raises(ValueError, match="POPPY_ID_SECRET"):
        Identities("short")


def test_a_poppy_shoppers_cart_is_the_one_their_chat_uses(ids):
    chat_cart = ids.for_turn(OWNER, "cnv_1", "msg_1").cart_id

    assert ids.poppy_cart(OWNER) == cart_user_id_for(chat_cart)


def test_a_cart_token_holds_one_cart_of_its_own(ids):
    token = ids.starting_cart_token("first-add-0001-aaaa")
    other = ids.starting_cart_token("first-add-0002-bbbb")

    assert ids.token_cart(token) == ids.token_cart(token)
    assert ids.token_cart(token) != ids.token_cart(other)
    assert ids.token_cart(token) != Identities("t" * 32).token_cart(token)
    assert ids.token_cart(token) != ids.poppy_cart(OWNER)


def test_a_key_too_short_to_name_a_cart_is_refused(ids):
    with pytest.raises(ValueError):
        ids.starting_cart_token("same-change")


@pytest.mark.parametrize("token", ["", "short", "a" * 42 + "!", "a" * 44])
def test_a_malformed_cart_token_is_refused(ids, token):
    with pytest.raises(ValueError, match="not a cart token"):
        ids.token_cart(token)
