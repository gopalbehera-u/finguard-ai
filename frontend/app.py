import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(page_title="FinGuard AI", page_icon="🏦")
st.title("🏦 FinGuard AI")
st.caption("Banking and finance support assistant. Demo with sample data only.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# show earlier messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

question = st.chat_input("Ask about accounts, loans, cards, fees...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(API_URL, json={"question": question}, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                answer, sources = data["answer"], data["sources"]
            except requests.RequestException:
                answer, sources = "Sorry, the service is not available right now.", []
        st.write(answer)
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )