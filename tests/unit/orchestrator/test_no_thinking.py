# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thinking stays off on every endpoint the models are served from.

On OpenRouter the chat template switch is ignored, so the vocabulary judge
reasoned for 400 to 1,200 tokens before answering, and one call in four spent
its whole budget reasoning and returned no answer at all.
"""

import types

from orchestrator.src.category_resolver import CatalogVocabularyJudge, ScopeQuestion
from orchestrator.src.runtime.runtime import DeepAgentsRuntime
from shared.model_config import NO_THINKING


def test_thinking_is_turned_off_for_nvidia_endpoints_and_openrouter() -> None:
    assert NO_THINKING["chat_template_kwargs"] == {"enable_thinking": False}
    assert NO_THINKING["reasoning"] == {"enabled": False}


def test_the_vocabulary_judge_asks_for_no_thinking() -> None:
    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = types.SimpleNamespace(content='{"a": {"dress": ["dresses"]}, "b": {}}')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    judge = CatalogVocabularyJudge(types.SimpleNamespace(llm_name=None))
    judge.enabled, judge.model_name = True, "model"
    judge.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )

    verdict = judge.judge([ScopeQuestion("dress")], [], subcategories=["dresses"], colours=[])

    assert sent["extra_body"] == NO_THINKING
    assert verdict.scopes == {"dress": ["dresses"]}


def test_the_shopping_assistant_model_asks_for_no_thinking(monkeypatch) -> None:
    monkeypatch.delenv("APP_LLM_FREQUENCY_PENALTY", raising=False)
    runtime = types.SimpleNamespace(
        config=types.SimpleNamespace(
            llm_api_key_env=None,
            llm_name="model",
            llm_port="http://llm.invalid/v1",
            llm_temperature=0,
            llm_max_output_tokens=512,
        ),
        _model_request_timeout=lambda: 30.0,
    )

    model = DeepAgentsRuntime._create_chat_model(runtime)

    assert model.extra_body == NO_THINKING
