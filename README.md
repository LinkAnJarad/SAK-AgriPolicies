
## Smart Agentic Knowledgebase for Philippine agricultural policies and frameworks

- A simple knowledge base of 68 FAOLEX documents (around 10-100 pages each) on agricultural policies and frameworks connected to a Langchain agent

![](images/screenshot.png)


## Details
- The agent is able to search the knowledgebase via lexical search and semantic search, as well as read whole documents if needed.
- Retrieved chunks/documents provenance list for sources of the LLM's answer
- Decisions model to estimate for faithfulness of the LLM answer to the retrieved chunks
- Stack: Langchain, FastAPI, Streamlit
- Bonus: knowledge graph visualization in streamlit UI

![](knowledge graph/knowledge_graph.png)
*Pruned knowledge graph of entities with degree >= 150*


## Metrics (on 15 question set)
|         | Raw RAG | With reranking |
|---------|---------|----------------|
| nDCG@10 | 0.78    | 0.83           |
---

![](images/doc_preview.png)
*Sample pages of documents in the knowledge base*

## Setup:
Create `.env` based on `.env.example`, fill in the variables. Any OpenAI-compatible endpoint is good.

Personally, I used OpenRouter for the LLM, [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), [Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), and OpenAI's decisions API. 

I recommend `uv` for the project manager and running it.

## Running:

1. Setup and ingest documents first:

```
uv venv
uv sync
uv run python -m data_download.download_pdfs
uv run python -m ingestion.ingest
```

2. Run FastAPI backend:

```
uv run uvicorn api.app:app --reload
```

3. Run Streamlit frontend:

```
uv run streamlit run frontend/app.py
```

Access at `http://localhost:8501/`.

## Knowledge graph details:
For each text chunk chunked by Docling, I extracted entities via [GLiNER-2.5](https://huggingface.co/fastino/gliner2.5-multi-v1), normalized and mapped common acronyms and aliases via `rapidfuzz`, then canonicalized any other entities via TF-IDF vector similarity, which was suprisingly effective.

---

### AI-assisted parts:

A large majority of this codebase is human-written. AI-assisted parts are:
- `knowledge_graph/entity_equivalents.json`
- `evaluation/benchmark.csv`
- `frontend/kg_page.py`
- knowledge graph plt rendering code in `knowledge_graph/create_knowledge_graph.py`
