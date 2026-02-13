# RAG Chatbot -- League of Legends Edition

A Retrieval-Augmented Generation (RAG) chatbot built with LangChain, ChromaDB, and LM Studio. Ask questions about League of Legends and get detailed, accurate answers powered entirely by local AI. No API keys, no cloud, no cost.

---

## What is RAG

RAG (Retrieval-Augmented Generation) solves a fundamental LLM problem: models don't know your data. Instead of fine-tuning, RAG retrieves relevant information from your documents and feeds it to the LLM as context.

```mermaid
flowchart LR
    subgraph Traditional LLM
        A1[User Question] --> B1[LLM] --> C1[Hallucinated Answer]
    end

    subgraph RAG
        A2[User Question] --> B2[Search Docs] --> C2[Relevant Chunks] --> D2[LLM + Chunks] --> E2[Accurate Answer]
    end
```

---

## Architecture

```mermaid
flowchart LR
    A[User Question] --> B[Embedding Model\nMiniLM]
    B --> C[ChromaDB\nVector Search]
    C --> D[Top K\nRelevant Chunks]
    D --> E[Prompt\nContext + Question]
    E --> F[LM Studio\nMistral-7B]
    F --> G[Detailed Answer]
```

---

## Indexing Pipeline

Before asking questions, your documents need to be processed and stored:

```mermaid
flowchart LR
    A["11 .txt Files\n~70KB Text"] -->|prepare_data.py| B["LangChain\nTextSplitter\n233 Chunks"]
    B -->|build_index.py| C["Embedding Model\nMiniLM\n384-dim Vectors"]
    C -->|build_index.py| D["ChromaDB\nOn Disk\n233 Vectors"]
```

---

## Project Structure

```
rag_app/
├── config.py
├── prepare_data.py
├── build_index.py
├── rag_engine.py
├── app.py
├── requirements.txt
├── data/
│   ├── game_overview.txt
│   ├── season2025_changes.txt
│   ├── champions_tanks_fighters.txt
│   ├── champions_mages.txt
│   ├── champions_assassins.txt
│   ├── champions_marksmen.txt
│   ├── champions_supports.txt
│   ├── items.txt
│   ├── objectives_strategy.txt
│   ├── ranked_and_esports.txt
│   └── runes_and_spells.txt
└── chroma_db/
```

---

## What Each File Does

| File | Purpose | LangChain Component |
|------|---------|-------------------|
| config.py | Central settings | -- |
| prepare_data.py | Load and chunk text files | DirectoryLoader, RecursiveCharacterTextSplitter |
| build_index.py | Embed and store vectors | HuggingFaceEmbeddings, Chroma.from_documents() |
| rag_engine.py | Retrieve and generate answers | Chroma.as_retriever(), ChatOpenAI, LCEL chain |
| app.py | Chat interface | Streamlit |

---

## What LangChain Replaces

This project was first built from scratch (no frameworks), then converted to LangChain. Here is what changed:

```mermaid
flowchart LR
    subgraph "Before (Manual)"
        A1[pathlib + loop] --> B1[Custom splitter]
        B1 --> C1[SentenceTransformer.encode]
        C1 --> D1[chromadb.PersistentClient]
        D1 --> E1[Manual retrieve + generate]
    end

    subgraph "After (LangChain)"
        A2[DirectoryLoader] --> B2[RecursiveCharacterTextSplitter]
        B2 --> C2[HuggingFaceEmbeddings]
        C2 --> D2[Chroma.from_documents]
        D2 --> E2[LCEL Chain]
    end
```

The LCEL chain is the biggest win, the entire RAG pipeline in one expression:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = chain.invoke("Who is Faker?")
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) | Convert text to 384-dim vectors |
| Vector DB | ChromaDB (persistent, on disk) | Store and search document vectors |
| LLM | LM Studio + Mistral-7B-Instruct | Generate answers locally on GPU |
| Framework | LangChain (LCEL) | Chain retrieval and generation |
| UI | Streamlit | Chat interface in browser |
| GPU | CUDA | Accelerates embeddings and LLM |

---

## Setup

### Prerequisites
- Python 3.10+
- [LM Studio](https://lmstudio.ai/) installed with a model loaded (Mistral-7B-Instruct recommended)
- NVIDIA GPU with CUDA (recommended)

### Steps

1. Install dependencies:
```bash
cd rag_app
pip install -r requirements.txt
```

2. Start LM Studio:
- Open LM Studio
- Download and load a model (Mistral-7B-Instruct recommended)
- Go to the Local Server tab and click Start Server
- It runs at http://localhost:1234

3. Build the index:
```bash
python build_index.py
```

4. Run the chatbot:
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## Usage

```
You: Who is Faker?

Bot: Faker, real name Lee Sang-hyeok, is widely considered the greatest
     League of Legends player of all time. He plays mid lane for T1
     (formerly SK Telecom T1) and has won 4 World Championships
     (2013, 2015, 2016, 2023). He has been playing professionally
     since 2013 and is known for his incredible mechanics...

     Sources: ranked_and_esports.txt
```

---

## How to Use Your Own Data

1. Delete the League of Legends .txt files from data/
2. Add your own .txt files (any topic)
3. Update COLLECTION_NAME in config.py
4. Rebuild the index: `python build_index.py`
5. Restart the app: `streamlit run app.py`

The RAG pipeline works with any text data.

---

## Key Settings (config.py)

| Setting | Default | What it does |
|---------|---------|-------------|
| CHUNK_SIZE | 800 | Characters per chunk |
| CHUNK_OVERLAP | 150 | Overlap between chunks |
| TOP_K | 5 | Number of chunks retrieved per question |
| EMBEDDING_MODEL | all-MiniLM-L6-v2 | Embedding model |
| LMSTUDIO_URL | http://localhost:1234/v1 | LM Studio local API |

---

## License

MIT
