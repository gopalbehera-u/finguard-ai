from finguard.graph.workflow import run_question


def main():
    print("FinGuard AI (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        state = run_question(q)
        print(f"Bot: {state['answer']}")
        if state.get("sources"):
            print(f"Sources: {sorted(set(state['sources']))}")
        print(f"[route: {state['route']}]")


if __name__ == "__main__":
    main()