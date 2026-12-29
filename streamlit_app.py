"""Optional Streamlit UI for the templates.

    pip install streamlit
    streamlit run streamlit_app.py

Three tabs: chat, ask-your-documents, and a classify/extract workbench.
The provider is whatever the environment says; with no key it runs the mock.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    import streamlit as st
except ModuleNotFoundError:  # keeps `python streamlit_app.py` honest
    raise SystemExit("Streamlit is not installed. Run: pip install streamlit")

from apptemplates import Chatbot, VectorIndex, answer, classify, extract, get_llm
from apptemplates.classify import DEFAULT_LABELS

DOCS = Path(__file__).parent / "data" / "docs"

st.set_page_config(page_title="AI app templates", page_icon="🧩", layout="centered")
llm = get_llm()
st.title("AI app templates")
st.caption(f"provider: {llm.name}{' · offline demo mode' if llm.is_mock else ''}")

chat_tab, rag_tab, tools_tab = st.tabs(["Chat", "Ask the docs", "Classify & extract"])

with chat_tab:
    if "bot" not in st.session_state:
        st.session_state.bot = Chatbot(llm=llm)
        st.session_state.log = []
    prompt = st.chat_input("Ask about an order, a refund, a delivery…")
    if prompt:
        reply = st.session_state.bot.reply(prompt)
        st.session_state.log.append(("you", prompt))
        st.session_state.log.append(("bot", reply))
    for who, text in st.session_state.log:
        with st.chat_message("user" if who == "you" else "assistant"):
            st.write(text)

with rag_tab:
    question = st.text_input("Question", "How long does delivery take inside Cairo?")
    if st.button("Answer", key="rag"):
        index = VectorIndex.from_folder(DOCS)
        result = answer(question, index, llm, k=3)
        st.write(result["answer"])
        st.dataframe(result["sources"], use_container_width=True)

with tools_tab:
    text = st.text_area(
        "Text",
        "I was charged twice for order ORD-5521, invoice INV-2291 shows 1,450 EGP. "
        "Reach me on sara@example.com.",
        height=120,
    )
    labels = st.text_input("Labels", ", ".join(DEFAULT_LABELS))
    if st.button("Classify", key="cls"):
        result = classify(text, tuple(x.strip() for x in labels.split(",")), llm)
        st.json(result.as_dict())
    fields = st.text_input("Fields to extract", "invoice_id, order_id, amount, email")
    if st.button("Extract", key="ext"):
        st.code(json.dumps(extract(text, [f.strip() for f in fields.split(",")], llm), ensure_ascii=False, indent=2))
