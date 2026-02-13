import streamlit as st
import rag_engine
import config

st.set_page_config(page_title="RAG Chatbot", layout="centered")


@st.cache_resource
def startup():
    rag_engine.load_engine()

with st.spinner("Loading models..."):
    startup()

st.title("RAG Chatbot")
st.caption("Ask anything about League of Legends - powered by local AI + LangChain.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve", 1, 10, 5)
    show_sources = st.checkbox("Show source chunks", value=True)
    st.divider()
    st.write(f"**LLM:** LM Studio (local)")
    st.write(f"**Embeddings:** {config.EMBEDDING_MODEL}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg and show_sources:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}**")
                    st.code(s["text"], language=None)

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = rag_engine.ask(prompt, top_k=top_k)
        st.markdown(answer)
        if show_sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}**")
                    st.code(s["text"], language=None)

    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": sources,
    })
