import os

import pytest

from finguard.model.loader import adapter_dir, load_model, model_info, pick_device

from langchain_core.documents import Document

from finguard.model.generate import answer_question, build_messages, get_prompts
def test_device_is_cpu_or_cuda():
    assert pick_device() in {"cpu", "cuda"}




def test_model_info_has_expected_keys():
    info = model_info()
    assert info["base_model"].startswith("Qwen/")
    assert set(info) == {"base_model", "adapter", "device"}


@pytest.mark.skipif(
    os.getenv("RUN_SLOW") != "1", reason="loads the real model; set RUN_SLOW=1"
)
def test_real_model_loads_and_answers():
    tokenizer, model = load_model()
    messages = [{"role": "user", "content": "Say hello in one short sentence."}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    assert len(text.strip()) > 0




def _doc(text="Savings rate is 3.5% per annum.", source="savings.pdf", page=2):
    return Document(page_content=text, metadata={"source": source, "page": page})


def test_prompt_contains_context_and_question():
    msgs = build_messages("What is the rate?", [_doc()])
    assert msgs[0]["role"] == "system"
    assert "[1] (savings.pdf, page 2)" in msgs[1]["content"]
    assert "What is the rate?" in msgs[1]["content"]


def test_no_docs_skips_the_model():
    def boom(_):
        raise AssertionError("model must not be called without context")

    ans = answer_question("What is the rate?", [], generator=boom)
    assert ans.used_model is False
    assert ans.text == get_prompts()["no_context_message"]


def test_answer_includes_sources():
    ans = answer_question("rate?", [_doc()], generator=lambda m: "The rate is 3.5% [1].")
    assert ans.text == "The rate is 3.5% [1]."
    assert ans.sources == ["savings.pdf, page 2"]
    assert ans.used_model is True