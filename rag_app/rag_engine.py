from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
import config


_chain = None
_retriever = None


def format_docs(docs):
    return "\n---\n".join(doc.page_content for doc in docs)


def load_engine():
    global _chain, _retriever

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"},
    )

    db = Chroma(
        persist_directory=str(config.CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=config.COLLECTION_NAME,
    )
    _retriever = db.as_retriever(search_kwargs={"k": config.TOP_K})

    llm = ChatOpenAI(
        base_url=config.LMSTUDIO_URL,
        api_key="not-needed",
        temperature=0.3,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("human", "You are a helpful League of Legends expert. Answer the question "
         "using ONLY the context provided. Give detailed, complete answers. "
         "If the answer is not in the context, say 'I don't have enough information.'\n\n"
         "Context:\n{context}\n\nQuestion: {question}"),
    ])

    _chain = (
        {"context": _retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def ask(question, top_k=None):
    if top_k:
        _retriever.search_kwargs["k"] = top_k

    answer = _chain.invoke(question)

    source_docs = _retriever.invoke(question)
    sources = [
        {"text": doc.page_content, "source": doc.metadata.get("source", "unknown")}
        for doc in source_docs
    ]
    return answer, sources
