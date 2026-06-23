# Ingestion-Traceability

A modular **FastAPI** service that makes document ingestion *traceable*: for every
uploaded document it reports the **chunks**, the **float embeddings**, their
**binary-quantized form**, and the **storage footprint** (logical + physical) of
what lands in the vector DB. It is backed by **Supabase Postgres + pgvector** and
ships a **hybrid retrieval pipeline** (binary Hamming → float cosine → cross-encoder
rerank → LLM) that uses binary quantization for speed *without* precision loss in
the final ranking. A **Streamlit demo UI** visualizes the whole flow.

> **Status:** verified end-to-end against a live **Supabase PostgreSQL 17.6 +
> pgvector 0.8.0** instance — ingestion, binary quantization (~32× storage
> saving) and the hybrid retrieval pipeline all run against the real database.

---

## Why "traceability"?

Each ingestion endpoint returns, per chunk:

- the chunk text and the **chunking strategy** used (it varies by document type),
- the **float32 embedding** (preview by default, full vector on request),
- the **binary embedding** (sign-bit quantized `bit(d)` as a 0/1 string),
- per-chunk **byte sizes**: content, float vector (`dim*4`), binary vector (`ceil(dim/8)`),
- aggregate **storage summary**: logical bytes, Postgres `pg_column_size` physical
  bytes for this document, total table size, and the float-vs-binary compression ratio,
- per-stage **timings** (extraction / chunking / embedding / storage).

---

## Architecture

```
app/
├── main.py                  # FastAPI app, lifespan (pgvector + table bootstrap)
├── core/
│   ├── config.py            # pydantic-settings (.env)
│   ├── database.py          # SQLAlchemy 2.0 engine/session, init_db()
│   ├── constants.py         # DocType <-> table <-> chunking strategy
│   └── logging.py
├── models/chunks.py         # one table per doc type: vector(384) + bit(384) + size cols
├── extractors/              # bytes/URL -> normalized text (usually markdown)
│   ├── pdf_extractor.py     #   PyMuPDF + pymupdf4llm -> markdown
│   ├── word_extractor.py    #   python-docx -> markdown
│   ├── excel_extractor.py   #   pandas -> per-sheet sections
│   ├── image_extractor.py   #   pytesseract OCR (graceful fallback)
│   └── link_extractor.py    #   httpx + BeautifulSoup + markdownify
├── chunking/                # strategy per doc type
│   ├── hierarchical.py      #   markdown header-aware (pdf, word, link)
│   ├── tabular.py           #   header-aware row groups (excel)
│   └── image_chunker.py     #   whole-image (image)
├── services/
│   ├── embedding_service.py # LangChain HuggingFace (BAAI/bge-small-en-v1.5)
│   ├── quantization.py      # sign-bit binary quantization + byte accounting
│   ├── storage_service.py   # persist + measure storage footprint
│   ├── ingestion_service.py # orchestration + traceability response
│   ├── reranker.py          # cross-encoder rerank
│   ├── llm_service.py       # pluggable LLM (ollama | openai | anthropic)
│   └── retrieval_service.py # hybrid pipeline orchestration
├── schemas/                 # pydantic request/response models
└── api/routes/              # pdf, word, excel, images, link, retrieval

streamlit_app.py             # visual demo UI (talks to the API over HTTP)
scripts/
├── smoke_test.py            # offline checks: chunking, quantization, hamming≈cosine
└── generate_report.py       # builds the project report PDF
```

### Document type → strategy → table

| Type  | Endpoint              | Extraction            | Chunking strategy        | Table          |
|-------|-----------------------|-----------------------|--------------------------|----------------|
| PDF   | `POST /ingest/pdf`    | PyMuPDF → markdown    | hierarchical (headers)   | `pdf_chunks`   |
| Word  | `POST /ingest/word`   | python-docx → markdown| hierarchical (headers)   | `word_chunks`  |
| Excel | `POST /ingest/excel`  | pandas → sheets       | tabular (row groups)     | `excel_chunks` |
| Image | `POST /ingest/images` | OCR (pytesseract)     | whole-image              | `image_chunks` |
| Link  | `POST /ingest/link`   | HTTP → markdown       | hierarchical (headers)   | `link_chunks`  |

### Hybrid retrieval (`POST /retrieve`)

```
query → embed(float32) + binary-quantize
  STAGE 1  Hamming distance on bit(384)      → top 100   (fast prefilter)
  STAGE 2  exact cosine on vector(384)       → top 20    (precision refine)
  STAGE 3  cross-encoder rerank              → top 5     (relevance)
  STAGE 4  LLM answer over reranked contexts → answer + citations
```

The binary vectors only *prefilter*; stages 2–3 use the retained full-precision
vectors and original text, so quantization adds **no precision loss** to the
final ranking. The response includes a per-stage `pipeline` trace
(candidates in/out + elapsed ms).

---

## Setup

> **Python version:** use **3.11 or 3.12**. The ML stack (PyTorch via
> sentence-transformers, numpy 1.26) does not yet publish wheels for 3.14.

### 1. Create a virtual environment & install

```bash
# Windows PowerShell, with a 3.11/3.12 interpreter:
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Set `DATABASE_URL` to your **Supabase** connection string, switching the scheme
to the psycopg v3 driver:

```
# Supabase dashboard → Project Settings → Database → Connection string (URI)
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@db.<ref>.supabase.co:5432/postgres
```

The app auto-runs `CREATE EXTENSION IF NOT EXISTS vector` and creates the
per-type tables on startup. (pgvector ≥ 0.7 is required for `bit` + Hamming
`<~>`; Supabase ships 0.8.x.)

### 3. (Optional) image OCR

Image ingestion uses Tesseract. Install the system binary
([UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki) on Windows)
or ingestion will still succeed and record image metadata only.

### 4. LLM provider

Default is local **Ollama** (`LLM_PROVIDER=ollama`, `LLM_MODEL=llama3.1`):

```bash
ollama pull llama3.1
```

Or set `LLM_PROVIDER=openai` / `anthropic` and the matching API key in `.env`.

### 5. Run

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

### 6. (Optional) Streamlit demo UI

With the API running, launch the visual front-end in another terminal:

```bash
streamlit run streamlit_app.py
# → open http://localhost:8501
```

The UI has two tabs:

- **Ingest & Trace** — upload a file (or paste a URL), then see the chunk count,
  float-vs-binary storage chart, compression ratio, per-stage timings, and every
  chunk's text, embedding preview, binary string and byte sizes.
- **Hybrid Retrieval** — run a query and inspect the per-stage pipeline trace
  (Hamming → cosine → rerank) plus each retrieved context's scores and the LLM answer.

It targets the API via a configurable **API base URL** (sidebar / `API_BASE_URL`
env var), so the same UI works locally or against a deployed backend.

---

## Usage examples

Ingest a PDF (full embeddings included):

```bash
curl -X POST "http://localhost:8000/ingest/pdf?include_embeddings=true" \
  -F "file=@/path/to/document.pdf"
```

Ingest a web page:

```bash
curl -X POST "http://localhost:8000/ingest/link" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/article"}'
```

Retrieve (hybrid pipeline + LLM answer):

```bash
curl -X POST "http://localhost:8000/retrieve" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the refund policy?", "doc_type": "pdf"}'
```

Smoke-test the local pipeline (no DB / no server needed):

```bash
python scripts/smoke_test.py
```

Generate the project report PDF (`Ingestion_Traceability_Project_Report.pdf`):

```bash
python scripts/generate_report.py
```

---

## Storage math (per chunk, 384-dim)

| Representation | Formula        | Bytes |
|----------------|----------------|-------|
| float32 vector | `384 * 4`      | 1536  |
| binary vector  | `ceil(384/8)`  | 48    |
| **ratio**      |                | ~32×  |

This is what the `storage` block in each ingestion response quantifies — both
the deterministic *logical* size and the *physical* size Postgres attributes.
