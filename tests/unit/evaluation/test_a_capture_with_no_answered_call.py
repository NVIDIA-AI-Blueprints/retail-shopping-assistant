# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A capture whose every call the endpoint refused says so.

Run 46880219723 had 1863 calls refused with a 429 and notebook 4 stopped on
`IndexError: list index out of range` in `build_trace` instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "notebook"))

import trace_capture  # noqa: E402


def test_build_trace_of_no_calls_is_empty() -> None:
    assert trace_capture.build_trace([]) == ([], [])


def test_capture_with_every_call_refused_names_the_refusals(monkeypatch, tmp_path) -> None:
    refused = {"status_code": "ERROR"}
    monkeypatch.setattr(trace_capture, "model_calls", lambda prefix, since: [refused, refused])
    monkeypatch.setattr(trace_capture, "check_against_replay", lambda manifest, results: [])

    with pytest.raises(RuntimeError, match=r"2 refused by the endpoint"):
        trace_capture.capture("trace-0a1b2c3d", "2026-12-02T12:00:00Z", tmp_path)


def test_messages_skips_incomplete_input_message_without_role() -> None:
    span = {
        "attributes": {
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": "hello",
            "llm.input_messages.1.message.content": "missing role",
        }
    }
    assert trace_capture.messages(span) == [{"role": "user", "content": "hello"}]
