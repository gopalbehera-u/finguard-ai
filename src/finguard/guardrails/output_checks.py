import re

from langchain_core.documents import Document

NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
CITATION_PATTERN = re.compile(r"\[\d+\]")
CURRENCY_PATTERN = re.compile(r"[$€£]|\busd\b|\beur\b|\bgbp\b|\bdollars?\b", re.IGNORECASE)

# Product name -> words that show a passage is actually about it.
PRODUCT_ALIASES = {
    "home loan": ["home loan", "housing loan", "mortgage"],
    "car loan": ["car loan", "auto loan", "vehicle loan"],
    "personal loan": ["personal loan"],
    "education loan": ["education loan", "student loan"],
    "credit card": ["credit card"],
    "debit card": ["debit card", "atm card"],
    "fixed deposit": ["fixed deposit", "term deposit"],
    "recurring deposit": ["recurring deposit"],
    "current account": ["current account"],
}


def numbers_in(text: str) -> set[float]:
    """All numbers in a text, normalized so '1,00,000' and '100000' match."""
    text = CITATION_PATTERN.sub("", text)
    found: set[float] = set()
    for match in NUMBER_PATTERN.findall(text):
        cleaned = match.rstrip(",").replace(",", "")
        try:
            found.add(float(cleaned))
        except ValueError:
            pass
    return found


def is_grounded(answer: str, docs: list[Document]) -> bool:
    """True if every number in the answer also appears in the retrieved passages."""
    context_numbers: set[float] = set()
    for doc in docs:
        context_numbers |= numbers_in(doc.page_content)
    return numbers_in(answer) <= context_numbers


def covers_topic(question: str, docs: list[Document]) -> bool:
    """False if the question names a product that the retrieved passages never mention."""
    q = question.lower()
    context = " ".join(d.page_content for d in docs).lower()
    for aliases in PRODUCT_ALIASES.values():
        if any(a in q for a in aliases) and not any(a in context for a in aliases):
            return False
    return True


def currency_grounded(answer: str, docs: list[Document]) -> bool:
    """False if the answer uses a currency symbol/word that the context never uses."""
    context = " ".join(d.page_content for d in docs).lower()
    found = {m.lower() for m in CURRENCY_PATTERN.findall(answer)}
    return all(c in context for c in found)



def citations_valid(answer: str, docs: list[Document]) -> bool:
    """True if every cited passage [n] exists and every number in the answer
    appears in at least one of the passages it cites."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    if not cited:
        return True  # no citation to check
    if any(n < 1 or n > len(docs) for n in cited):
        return False  # cites a passage that does not exist
    cited_numbers: set[float] = set()
    for n in cited:
        cited_numbers |= numbers_in(docs[n - 1].page_content)
    return numbers_in(answer) <= cited_numbers





def repair_citations(answer: str, docs: list[Document]) -> str:
    """Rewrite [n] markers so they point to the passages that contain the
    answer's numbers. Answers without numbers, or with numbers not found in
    any passage, are returned unchanged."""
    nums = numbers_in(answer)
    if not nums:
        return answer

    already_cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    passage_numbers = [numbers_in(d.page_content) for d in docs]

    chosen: set[int] = set()
    for num in nums:
        holders = [i for i, pn in enumerate(passage_numbers, start=1) if num in pn]
        if not holders:
            return answer  # unknown number: leave it for is_grounded to reject
        keep = [i for i in holders if i in already_cited]
        chosen.add(keep[0] if keep else holders[0])

    body = CITATION_PATTERN.sub("", answer)
    body = re.sub(r"\s+", " ", body).strip()
    markers = " " + "".join(f"[{i}]" for i in sorted(chosen))
    if body.endswith("."):
        return body[:-1].rstrip() + markers + "."
    return body + markers


def cited_passages_match_product(question: str, answer: str, docs: list[Document]) -> bool:
    """If the question names a product, every passage the answer cites must
    mention that product. Stops 'credit card fee' being quoted for a debit card."""
    q = question.lower()
    wanted = [aliases for aliases in PRODUCT_ALIASES.values() if any(a in q for a in aliases)]
    if not wanted:
        return True
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    for n in cited:
        if 1 <= n <= len(docs):
            text = docs[n - 1].page_content.lower()
            if not any(any(a in text for a in aliases) for aliases in wanted):
                return False
    return True