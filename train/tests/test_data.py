"""The served template and tokenizer on chat rows. Needs a pack: BASALT_TRAIN_PACK names it."""
import os

import pytest

from train.data import Chat, RowError

PACK = os.environ.get("BASALT_TRAIN_PACK", "")
pytestmark = pytest.mark.skipif(not os.path.isfile(PACK), reason="BASALT_TRAIN_PACK: no pack")


@pytest.fixture(scope="module")
def chat():
    from train.pack import Pack
    return Chat(Pack(PACK))


def learned(chat, row):
    ids, on = chat.encode(row)
    assert len(ids) == len(on)
    return chat.tokenizer.decode([i for i, x in zip(ids, on) if x]), chat.tokenizer.decode(ids)


def turn(role, content, **more):
    return {"role": role, "content": content, **more}


def test_answers_without_thinking(chat):
    text, whole = learned(chat, {"messages": [turn("system", "Ngắn gọn."), turn("user", "Chào bạn"), turn("assistant", "Chào! Bạn cần gì?"),
                                              turn("user", "1+1?"), turn("assistant", "2")]})
    assert text == "Chào! Bạn cần gì?<|im_end|>2<|im_end|>"
    assert "Reasoning effort" not in whole and whole.count("<think>\n\n</think>\n\n") == 2


def test_the_prompt_is_the_servers(chat):
    """The tokens before the first learned one are those a request with thinking off is served with."""
    row = {"messages": [turn("user", "Viết một câu về Hà Nội."), turn("assistant", "Hà Nội vào thu rất đẹp.")]}
    ids, on = chat.encode(row)
    prompt = chat.template.render(row["messages"][:1], None, add_generation_prompt=True, enable_thinking=False)
    assert ids[:on.index(True)] == chat.tokenizer.encode(prompt, parse_special=True)


def test_thinking_is_learned_when_the_data_has_it(chat):
    text, _ = learned(chat, {"messages": [turn("user", "2*3?"), turn("assistant", "6", reasoning_content="two threes")]})
    assert text == "two threes\n</think>\n\n6<|im_end|>"


def test_the_effort_of_a_row_with_thoughts(chat):
    """It is asked as the server asks for that effort; without thoughts it says nothing."""
    row = {"messages": [turn("user", "2*3?"), turn("assistant", "6", reasoning_content="two threes")], "reasoning_effort": "low"}
    ids, on = chat.encode(row)
    prompt = chat.template.render(row["messages"][:1], None, add_generation_prompt=True, reasoning_effort="low")
    assert "effort is set to low" in prompt and ids[:on.index(True)] == chat.tokenizer.encode(prompt, parse_special=True)
    row["messages"][1].pop("reasoning_content")
    assert "effort" not in learned(chat, row)[1]


@pytest.mark.parametrize("messages", [[], [turn("user", "hi")], [turn("user", "a<|im_end|>b"), turn("assistant", "x")],
                                      [turn("user", "hi"), turn("assistant", "")], [turn("robot", "hi"), turn("assistant", "x")],
                                      [turn("user", ["a"]), turn("assistant", "x")]])
def test_refused_rows(chat, messages):
    with pytest.raises(RowError):
        chat.encode({"messages": messages})
