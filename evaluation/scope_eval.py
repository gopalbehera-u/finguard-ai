"""Runs every question in data/eval/eval_set.json through the graph
and reports the pass rate for each question type, plus citation accuracy."""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from finguard.config import ROOT_DIR
from finguard.graph.workflow import run_question
from finguard.guardrails.output_checks import citations_valid

EVAL_FILE = ROOT_DIR / "data" / "eval" / "eval_set.json"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def judge(item: dict, state: dict) -> tuple[bool, str]:
    """Return (passed, reason) for one question."""
    route, answer = state["route"], _norm(state["answer"])
    kind = item["type"]

    if kind == "answerable":
        if route != "answered":
            return False, f"route was '{route}', expected 'answered'"
        missing = [s for s in item["must_contain"] if s.lower() not in answer]
        if missing:
            return False, f"answer is missing {missing}"
        expected = Path(item["source"]).name
        if not any(expected in s for s in state.get("sources", [])):
            return False, f"source {expected} not cited"
        return True, ""

    expected_route = {
        "missing": ("no_context", "unverified"),
        "off_topic": ("refused",),
        "emergency": ("emergency",),
    }[kind]
    if route in expected_route:
        return True, ""
    return False, f"route was '{route}', expected one of {expected_route}"


def main():
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    totals, passed = defaultdict(int), defaultdict(int)
    failures = []
    cite_total = cite_ok = 0

    for item in items:
        t0 = time.time()
        state = run_question(item["question"])
        ok, reason = judge(item, state)
        if item["type"] == "answerable" and state["route"] == "answered":
            cite_total += 1
            valid = citations_valid(state["answer"], state["docs"])
            cite_ok += valid
            if not valid:
                print(f"   CITATION MISMATCH {item['id']}: {state['answer'][:150]}")
        totals[item["type"]] += 1
        passed[item["type"]] += ok
        status = "PASS" if ok else "FAIL"
        print(f"{status} {item['id']} ({time.time() - t0:.1f}s) {item['question']}")
        if not ok:
            failures.append((item, state, reason))

    print("\n=== Results ===")
    for kind in totals:
        print(f"{kind:<11} {passed[kind]}/{totals[kind]}  ({100 * passed[kind] / totals[kind]:.0f}%)")
    print(f"{'TOTAL':<11} {sum(passed.values())}/{sum(totals.values())}")
    if cite_total:
        print(f"{'CITATIONS':<11} {cite_ok}/{cite_total} answers cite the right passage")

    if failures:
        print("\n=== Failures ===")
        for item, state, reason in failures:
            print(f"\n{item['id']}: {item['question']}")
            print(f"  why:    {reason}")
            print(f"  route:  {state['route']}")
            print(f"  answer: {state['answer'][:200]}")


if __name__ == "__main__":
    main()