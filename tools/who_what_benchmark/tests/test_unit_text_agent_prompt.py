# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from whowhatbench.text_agent_evaluator import TextAgentEvaluator

MESSAGES = [
    {"role": "user", "content": "Find <b>it's</b>"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": {"query": "<b>it's</b>"}}}],
    },
]
# "type" goes before "function" and "name" before "description", so sorted keys are noticed.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Items with price < 10 & stock > 0, e.g. the user's cart, caf\u00e9",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
]


def render(template, tools=TOOLS):
    evaluator = object.__new__(TextAgentEvaluator)
    return evaluator._render_messages_to_prompt(MESSAGES, tools, template)


def test_tools_are_rendered_without_html_escaping_or_sorted_keys():
    assert render("{{ tools[0] | tojson }}") == (
        '{"type": "function", "function": {"name": "search", '
        '"description": "Items with price < 10 & stock > 0, e.g. the user\'s cart, caf\u00e9", '
        '"parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}'
    )


@pytest.mark.parametrize(
    "template",
    [
        "{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}",
        "{{ tools | tojson(indent=4) }}",
        "{{ tools | tojson(ensure_ascii=True) }}",
        "{{ tools | tojson(separators=(',', ':')) }}",
        "{{ tools | tojson(sort_keys=True) }}",
        "{{ messages[1].tool_calls[0].function.arguments | tojson }}",
        "{% for message in messages %}\n    {% if message.content %}\n<|{{ message.role }}|>\n"
        "{{ message.content }}\n    {% endif %}\n{% endfor %}\n{% if add_generation_prompt %}\n<|assistant|>\n{% endif %}",
    ],
    ids=["tools", "indent", "ensure_ascii", "separators", "sort_keys", "tool_call_arguments", "block_whitespace"],
)
def test_prompt_matches_transformers(template):
    expected, _ = render_jinja_template(
        conversations=[MESSAGES], tools=TOOLS, chat_template=template, add_generation_prompt=True
    )

    assert render(template) == expected[0]


def test_prompt_without_tools_is_unchanged():
    assert render("{{ messages[0]['content'] }}|{{ tools }}", tools=None) == "Find <b>it's</b>|None"
