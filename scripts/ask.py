import sys
import time

from finguard.model.generate import answer_question
from finguard.retrieval.retriever import get_retriever

DEFAULTS = [
    "What is the interest rate for balances above 1,00,000?",
    "What is the non-maintenance charge?",
    "How often is interest credited?",
    "What is the home loan interest rate?",
]


def main():
    retriever = get_retriever()
    for q in sys.argv[1:] or DEFAULTS:
        t0 = time.time()
        docs = retriever.invoke(q)
        scores = [d.metadata["similarity"] for d in docs]
        ans = answer_question(q, docs)
        print(f"\nQ: {q}")
        print(f"Retrieved: {len(docs)} chunks, similarity {scores}")
        for d in docs:
            print("   >", d.page_content.replace("\n", " | ")[:400])
        print(f"A: {ans.text}")
        print(f"Sources: {ans.sources} | grounded: {ans.grounded} | {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()