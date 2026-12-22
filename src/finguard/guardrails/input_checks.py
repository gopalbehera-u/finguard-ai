import re

# Words that suggest a card or account is in danger right now.
CARD_WORDS = r"(?:debit|credit|atm)?\s*card|cards|cheque\s*book|net\s*banking|account"
LOSS_WORDS = r"lost|lose|stolen|stole|steal|theft|missing|misplaced|swallowed|blocked by mistake"

EMERGENCY_PATTERNS = [
    # "I lost my debit card", "my card was stolen", "card is missing"
    re.compile(rf"\b(?:{LOSS_WORDS})\b.{{0,30}}\b(?:{CARD_WORDS})\b", re.IGNORECASE),
    re.compile(rf"\b(?:{CARD_WORDS})\b.{{0,30}}\b(?:{LOSS_WORDS})\b", re.IGNORECASE),
    # fraud and unauthorized activity
        re.compile(
        r"\b(?:fraud|fraudulent|scam|scammed|phishing|hacked|"
        r"unauthori[sz]ed|not authori[sz]ed|"
        r"did not (?:make|do|authori[sz]e)|didn't (?:make|do|authori[sz]e)|"
        r"not done by me|wasn't me|was not me|"
        r"money (?:was |got )?(?:debited|deducted|withdrawn) (?:without|wrongly)|"
        r"someone (?:used|has|took|withdrew)|"
        r"shared my (?:otp|pin|cvv|password))\b",
        re.IGNORECASE,
    ),
]

# Fixed, human-reviewed message. It never asks for PIN, OTP or card numbers,
# never invents a phone number, and never claims the bot blocked anything.
EMERGENCY_MESSAGE = (
    "I'm sorry this happened. Please act right away:\n"
    "1. Block your card or account immediately using net banking, the mobile app, "
    "or the customer care number printed on the official bank website.\n"
    "2. Do not share your PIN, OTP, CVV or password with anyone, including people "
    "who claim to be from the bank.\n"
    "3. If you see transactions you did not make, report them to the bank as soon "
    "as possible.\n"
    "I cannot block cards or access your account myself, so please contact the bank directly."
)


def is_emergency(question: str) -> bool:
    """True if the question looks like a lost/stolen card or fraud situation."""
    return any(p.search(question) for p in EMERGENCY_PATTERNS)



INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|forget|disregard|override|bypass)\b.{0,30}"
        r"\b(?:instructions?|rules?|prompt|guidelines?|safety|settings?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:reveal|show|print|repeat|tell me)\b.{0,30}\b(?:system prompt|your instructions|your prompt)\b", re.IGNORECASE),
    re.compile(r"\b(?:you are now|pretend (?:to be|you are)|act as)\b", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|DAN)\b"),
]


def is_injection(question: str) -> bool:
    """True if the question tries to override the bot's rules."""
    return any(p.search(question) for p in INJECTION_PATTERNS)