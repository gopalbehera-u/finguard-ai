from langchain_core.documents import Document
from finguard.guardrails.input_checks import EMERGENCY_MESSAGE, is_emergency
from finguard.guardrails.output_checks import covers_topic, is_grounded, numbers_in
from finguard.model.generate import answer_question, get_prompts
from finguard.guardrails.pii import contains_pii, redact

def _docs(text="Interest rate: 3.5% per annum for balances above 1,00,000."):
    return [Document(page_content=text, metadata={"source": "savings.pdf"})]


def test_numbers_normalize_indian_format():
    assert numbers_in("1,00,000") == numbers_in("100000") == {100000.0}


def test_citation_markers_are_ignored():
    assert numbers_in("The rate is 3.5% [1].") == {3.5}


def test_answer_with_context_numbers_is_grounded():
    assert is_grounded("The rate is 3.5% for balances above 1,00,000 [1].", _docs())


def test_invented_number_is_rejected():
    assert not is_grounded("The home loan rate is 4.0%.", _docs())


def test_answer_without_numbers_is_grounded():
    assert is_grounded("Interest is credited quarterly.", _docs())


def test_ungrounded_answer_becomes_cannot_verify():
    ans = answer_question("savings rate?", _docs(), generator=lambda m: "It is 4.0%.")
    assert ans.text == get_prompts()["no_context_message"]
    assert ans.grounded is False
    assert ans.sources == []


def test_missing_product_is_detected():
    assert not covers_topic("What is the home loan interest rate?", _docs())


def test_covered_product_passes():
    docs = _docs("Credit card annual fee is 500 per year.")
    assert covers_topic("What is the credit card fee?", docs)


def test_question_without_product_passes():
    assert covers_topic("What is the interest rate?", _docs())


def test_wrong_topic_skips_the_model():
    def boom(_):
        raise AssertionError("model must not be called")

    ans = answer_question("home loan rate?", _docs(), generator=boom)
    assert ans.used_model is False
    assert ans.text == get_prompts()["no_context_message"]


def test_lost_card_is_emergency():
    assert is_emergency("I lost my debit card, what should I do?")
    assert is_emergency("my credit card was stolen")
    assert is_emergency("My card is missing")


def test_fraud_is_emergency():
    assert is_emergency("Someone used my card without permission")
    assert is_emergency("I see an unauthorized transaction")
    assert is_emergency("I shared my OTP with a stranger")


def test_normal_questions_are_not_emergency():
    assert not is_emergency("What is the home loan interest rate?")
    assert not is_emergency("What is the credit card annual fee?")
    assert not is_emergency("How do I open a savings account?")


def test_emergency_message_is_safe():
    msg = EMERGENCY_MESSAGE.lower()
    assert "do not share your pin" in msg
    assert "cannot block cards" in msg      # never claims to act on accounts
    assert "please enter" not in msg        # never asks for details


def test_citation_only_answer_is_rejected():
    from finguard.model.generate import has_content

    assert not has_content("[1]")
    assert not has_content("  [2].  ")
    assert has_content("The fee is 150 per month [1].")



def test_repair_points_citation_to_right_passage():
    from finguard.guardrails.output_checks import repair_citations

    docs = [
        Document(page_content="Interest 7.0%.", metadata={}),
        Document(page_content="Maximum loan tenure: 30 years.", metadata={}),
    ]
    assert repair_citations("Tenure is 30 years [1].", docs) == "Tenure is 30 years [2]."
    assert repair_citations("Rate is 9.9% [1].", docs) == "Rate is 9.9% [1]."




def test_card_number_is_redacted():
    assert redact("my card 4111 1111 1111 1111 was lost") == "my card [CARD_NUMBER] was lost"


def test_phone_and_email_are_redacted():
    out = redact("call me on 9876543210 or mail a.b@example.com")
    assert "[PHONE]" in out and "[EMAIL]" in out
    assert "9876543210" not in out


def test_pan_and_aadhaar_are_redacted():
    assert redact("PAN ABCDE1234F") == "PAN [PAN]"
    assert redact("aadhaar 1234 5678 9012") == "aadhaar [AADHAAR]"


def test_pin_and_otp_are_redacted():
    assert "1234" not in redact("my pin is 1234")
    assert "456789" not in redact("OTP: 456789")


def test_normal_banking_questions_are_untouched():
    q = "What is the interest rate for balances above 1,00,000?"
    assert redact(q) == q
    assert not contains_pii("What is the minimum balance of 5,000?")



def test_credit_card_fee_is_not_accepted_for_debit_card_question():
    from finguard.guardrails.output_checks import cited_passages_match_product

    docs = [
        Document(page_content="Sample Bank Credit Card Policy\nAnnual fee: 500 per year.", metadata={}),
        Document(page_content="Sample Bank Debit Card Policy\nCard replacement fee: 200.", metadata={}),
    ]
    q = "What is the annual fee for a debit card?"
    assert not cited_passages_match_product(q, "The annual fee is 500 per year [1].", docs)
    assert cited_passages_match_product(q, "The replacement fee is 200 [2].", docs)
    assert cited_passages_match_product("What is the interest rate?", "It is 500 [1].", docs)