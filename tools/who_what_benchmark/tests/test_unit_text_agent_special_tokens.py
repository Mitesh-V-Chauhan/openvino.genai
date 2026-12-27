# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from whowhatbench.text_agent_evaluator import TextAgentEvaluator

MESSAGES = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "bye"},
]
TEMPLATES = {
    "bos_and_eos": "{{ bos_token }}{% for m in messages %}{{ ' ' + m['content'] }}"
    "{% if m['role'] == 'assistant' %}{{ ' ' + eos_token }}{% endif %}{% endfor %}",
    "eos_only": "{% for m in messages %}{{ m['content'] + ' ' + eos_token + ' ' }}{% endfor %}",
    "no_special_tokens": "{% for m in messages %}{{ m['content'] + ' ' }}{% endfor %}",
}


class FakeModel:
    device = "cpu"

    def forward(self, input_ids, attention_mask):
        pass

    def generate(self, input_ids, **kwargs):
        self.input_ids = input_ids[0].tolist()
        return torch.cat([input_ids, torch.tensor([[3]])], dim=1)


def make_tokenizer(chat_template):
    """A tokenizer that adds BOS to plain text, as those of Llama and Mistral do."""
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2, "hi": 3, "hello": 4, "bye": 5}, "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tokenizer.chat_template = chat_template
    return tokenizer


@pytest.mark.parametrize(
    "name, expected",
    [
        ("bos_and_eos", [1, 3, 4, 2, 5]),
        ("eos_only", [3, 2, 4, 2, 5, 2]),
        ("no_special_tokens", [3, 4, 5]),
    ],
)
@pytest.mark.parametrize("explicit_template", [True, False], ids=["loaded_template", "tokenizer_template"])
def test_model_gets_the_tokens_of_the_chat_template(name, expected, explicit_template):
    tokenizer = make_tokenizer(TEMPLATES[name])
    evaluator = object.__new__(TextAgentEvaluator)
    evaluator.max_new_tokens = 1
    model = FakeModel()

    answer = evaluator._generate_non_genai(
        model, tokenizer, {"messages": MESSAGES}, TEMPLATES[name] if explicit_template else None
    )

    assert tokenizer("hi")["input_ids"] == [1, 3]
    assert model.input_ids == expected
    assert (
        model.input_ids
        == tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, return_dict=True)["input_ids"]
    )
    assert answer == "hi"
