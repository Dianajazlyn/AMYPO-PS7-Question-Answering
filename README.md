# AMYPO PS7 — Local Database Question-Answering System

A document-grounded RAG question-answering demo with a Streamlit interface, ChromaDB vector store, local text embeddings, and hosted Groq inference.

## Features
- Ask natural-language questions over indexed documents.
- Chunk and embed source files; retrieve relevant passages from ChromaDB.
- Generate answers through Groq's hosted chat API.
- Display source passage IDs, snippets and a retrieval-based confidence score.
- Upload TXT, Markdown, PDF, DOCX and CSV files from the Streamlit sidebar.
- Keep the FastAPI endpoints for local/API use.

## Cloud deployment (free-tier demo)
This version is designed for **Streamlit Community Cloud**. The Streamlit UI calls the RAG pipeline directly, so the cloud deployment does not need a separate FastAPI server.

1. Create a Groq API key at https://console.groq.com/keys.
2. Create a public GitHub repository and upload the contents of this folder.
3. Open https://share.streamlit.io/ and choose **Create app**.
4. Select your repository, branch `main`, and entrypoint `ui/streamlit_app.py`.
5. In **Advanced settings → Secrets**, add:

   ```toml
   GROQ_API_KEY = "paste_your_key_here"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```

6. Deploy. Streamlit will provide a public `*.streamlit.app` URL.

Do not commit your API key to GitHub. Add it only through Streamlit Secrets.

## Local run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set `GROQ_API_KEY` in your environment, then run:

```bash
streamlit run ui/streamlit_app.py
```

The FastAPI service can also be run separately from the repository root:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Architecture

- `app/chunking.py` — document extraction and chunking.
- `app/store.py` — ChromaDB persistent vector store and local embedding function.
- `app/rag.py` — retrieval, relevance gate, grounded prompt and source citations.
- `app/llm.py` — Groq hosted inference adapter.
- `app/main.py` — FastAPI endpoints for API/local use.
- `ui/streamlit_app.py` — Streamlit chat interface and document uploader.

## Important free-hosting limitations

- Streamlit Community Cloud apps sleep after inactivity and have resource limits; this is suitable for a finalist demo, not guaranteed always-on production hosting.
- Its local filesystem should be treated as temporary. The sample documents are indexed again when the app starts, but documents uploaded during a session may be lost after a restart/redeploy. For durable user uploads, add a persistent database/object store later.
- Groq free-tier model availability and rate limits can change. If the selected model is unavailable for your account, change `GROQ_MODEL` in Streamlit Secrets to a currently enabled model from the Groq console.
- Prompts and retrieved document passages are sent to Groq for answer generation. Do not upload confidential, personal, or restricted records without authorization and review of the provider's data terms.

## Demo questions
- What is the minimum attendance required?
- What is the program fee and how is it paid?
- What are the placement eligibility criteria?
- Who is the principal of AMYPO?

The included documents are sample knowledge-base content. Replace or supplement them with approved hackathon demonstration data before presenting.
