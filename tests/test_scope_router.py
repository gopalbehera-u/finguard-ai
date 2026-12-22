import pytest

from finguard.scope.scope_router import (
    GREETING_MESSAGE,
    REFUSAL_MESSAGE,
    get_scope_router,
    response_for,
)


@pytest.fixture(scope="module")
def router():
    return get_scope_router()


# These questions are NOT in the example files, so they test real generalization.
@pytest.mark.parametrize("question", [
    "What is the interest rate on my savings account?",
    "How to apply for a car loan?",
    "What are the fees for a debit card?",
    "What is a fixed deposit?",
    "How do I report a stolen card?",
])
def test_banking_questions_are_in_scope(router, question):
    assert router.check(question).in_scope is True


@pytest.mark.parametrize("question", [
    "What is a vector database?",
    "Write a function to reverse a string",
    "Who is the best cricketer?",
    "How to cook pasta?",
    "What is deep learning?",
])
def test_off_topic_questions_are_refused(router, question):
    assert router.check(question).in_scope is False


@pytest.mark.parametrize("text", ["hi", "Hello!", "thanks", "Good morning"])
def test_greetings_get_welcome(router, text):
    result = router.check(text)
    assert result.label == "greeting"
    assert response_for(result) == GREETING_MESSAGE


def test_empty_question_is_refused(router):
    assert router.check("   ").in_scope is False


def test_refusal_message_for_off_topic(router):
    assert response_for(router.check("What is RAG?")) == REFUSAL_MESSAGE


def test_in_scope_returns_no_fixed_reply(router):
    assert response_for(router.check("What is the home loan interest rate?")) is None