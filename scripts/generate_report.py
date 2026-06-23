"""Generate the project report PDF for Ingestion-Traceability.

Run:  python scripts/generate_report.py
Output: Ingestion_Traceability_Project_Report.pdf (project root)
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parents[1] / "Ingestion_Traceability_Project_Report.pdf"

NAVY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#2E6E9E")
LIGHT = colors.HexColor("#EAF1F7")
GREY = colors.HexColor("#555555")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=NAVY, spaceBefore=14, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=ACCENT, spaceBefore=10, spaceAfter=5)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=6, spaceAfter=2)
CODE = ParagraphStyle("Code", parent=styles["Code"], fontSize=8.5, leading=11, textColor=colors.HexColor("#202020"))
TITLE = ParagraphStyle("Title", parent=styles["Title"], fontSize=26, textColor=NAVY, alignment=TA_CENTER, leading=30)
SUB = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=13, textColor=GREY, alignment=TA_CENTER, spaceBefore=8)
SMALL = ParagraphStyle("Small", parent=styles["Normal"], fontSize=9, textColor=GREY, alignment=TA_CENTER)


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BULLET):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=10, value="•") for i in items],
        bulletType="bullet", start="•", leftIndent=12,
    )


def table(data, col_widths, header=True):
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    t.setStyle(TableStyle(style))
    return t


def hr():
    return HRFlowable(width="100%", thickness=0.6, color=ACCENT, spaceBefore=4, spaceAfter=8)


def build():
    story = []

    # ---------- Cover ----------
    story += [Spacer(1, 4 * cm)]
    story += [p("Ingestion-Traceability", TITLE)]
    story += [p("A Traceable Document Ingestion &amp; Hybrid Retrieval System", SUB)]
    story += [Spacer(1, 0.4 * cm)]
    story += [p("Per-type chunking · binary-quantized embeddings · storage accounting · "
                "Hamming → cosine → rerank → LLM retrieval", SUB)]
    story += [Spacer(1, 2.2 * cm)]
    story += [p("Built with FastAPI · LangChain · HuggingFace · Supabase Postgres + pgvector", SMALL)]
    story += [Spacer(1, 0.3 * cm)]
    story += [p(f"Report generated: {date.today().isoformat()}", SMALL)]
    story += [PageBreak()]

    # ---------- 1. Abstract ----------
    story += [p("1. Abstract", H1), hr()]
    story += [p(
        "Ingestion-Traceability is a modular FastAPI service that makes document ingestion fully "
        "<b>traceable</b>. For every uploaded document it records and returns the produced "
        "<b>chunks</b>, the generated <b>vector embeddings</b>, their <b>binary-quantized form</b>, and the "
        "exact <b>storage footprint</b> in the vector database. Each supported document type "
        "(PDF, Word, Excel, Image, Link) is handled by its own extractor and an associated "
        "chunking strategy, and is stored in its own table. The system is backed by "
        "<b>Supabase Postgres with the pgvector extension</b>, and serves a <b>hybrid retrieval "
        "pipeline</b> that uses fast binary (Hamming) search as a prefilter, exact float "
        "(cosine) refinement, cross-encoder reranking, and a Large Language Model for final "
        "answer generation — combining the speed and storage savings of binary embeddings "
        "with the precision of full float embeddings.")]

    # ---------- 2. Objectives ----------
    story += [p("2. Objectives", H1), hr()]
    story += [bullets([
        "Expose a separate ingestion endpoint for each document type (PDF, Word, Excel, Image, Link).",
        "Apply a chunking strategy appropriate to each document type.",
        "Generate embeddings with a LangChain embedding model and quantize them to binary.",
        "Store both full-precision and binary embeddings in pgvector, one table per type.",
        "Return full traceability per ingestion: chunks, embeddings, binary embeddings and storage size.",
        "Implement a hybrid retrieval pipeline that is fast (binary) yet lossless in final ranking (float).",
        "Keep the codebase production-grade: modular, typed, configurable and documented.",
    ])]

    # ---------- 3. Technology Stack ----------
    story += [p("3. Technology Stack", H1), hr()]
    story += [table([
        ["Layer", "Technology", "Purpose"],
        ["API framework", "FastAPI + Uvicorn", "Modular REST endpoints, async, auto OpenAPI/Swagger docs"],
        ["Validation", "Pydantic v2 / pydantic-settings", "Typed request/response schemas and .env configuration"],
        ["Vector DB", "Supabase Postgres 17.6 + pgvector 0.8.0", "Stores vector(384) + bit(384), cosine & Hamming search"],
        ["ORM / driver", "SQLAlchemy 2.0 + psycopg v3", "Models, sessions, per-type tables"],
        ["Embeddings", "LangChain + HuggingFace (BAAI/bge-small-en-v1.5)", "384-dim sentence embeddings (local, free)"],
        ["Reranker", "sentence-transformers CrossEncoder (ms-marco-MiniLM)", "Relevance reranking of candidates"],
        ["LLM", "Pluggable: Ollama / OpenAI / Anthropic", "Final answer generation over retrieved context"],
        ["Extraction", "PyMuPDF, python-docx, pandas, pytesseract, BeautifulSoup", "Per-type document parsing"],
        ["Quantization", "NumPy (sign-bit + bit-packing)", "Float → binary embedding conversion"],
    ], [3.0 * cm, 5.6 * cm, 7.4 * cm])]

    # ---------- 4. Architecture ----------
    story += [PageBreak(), p("4. System Architecture", H1), hr()]
    story += [p(
        "The codebase follows a clean, layered FastAPI structure. Each concern is isolated so a "
        "new document type or embedding model can be added with minimal change.")]
    story += [p("Per-document-type mapping (type → extraction → chunking → table):", H2)]
    story += [table([
        ["Type", "Endpoint", "Extraction", "Chunking strategy", "Table"],
        ["PDF", "POST /ingest/pdf", "PyMuPDF → Markdown", "Hierarchical (header-aware)", "pdf_chunks"],
        ["Word", "POST /ingest/word", "python-docx → Markdown", "Hierarchical (header-aware)", "word_chunks"],
        ["Excel", "POST /ingest/excel", "pandas → sheets", "Tabular (row groups)", "excel_chunks"],
        ["Image", "POST /ingest/images", "pytesseract OCR", "Whole-image", "image_chunks"],
        ["Link", "POST /ingest/link", "HTTP → Markdown", "Hierarchical (header-aware)", "link_chunks"],
    ], [1.6 * cm, 3.4 * cm, 3.6 * cm, 4.2 * cm, 3.0 * cm])]

    story += [Spacer(1, 0.3 * cm), p("Project layout:", H2)]
    layout = (
        "app/<br/>"
        "├── main.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# FastAPI app + lifespan (pgvector + table bootstrap)<br/>"
        "├── core/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# config, database, constants, logging<br/>"
        "├── models/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# SQLAlchemy tables: vector(384)+bit(384)+size cols<br/>"
        "├── extractors/&nbsp;# pdf, word, excel, image, link → normalized text<br/>"
        "├── chunking/&nbsp;&nbsp;&nbsp;# hierarchical, tabular, whole-image strategies<br/>"
        "├── services/&nbsp;&nbsp;&nbsp;# embedding, quantization, storage, ingestion, reranker, llm, retrieval<br/>"
        "├── schemas/&nbsp;&nbsp;&nbsp;&nbsp;# pydantic request/response models<br/>"
        "└── api/routes/&nbsp;# one router per type + retrieval"
    )
    story += [p(layout, CODE)]

    # ---------- 5. Ingestion pipeline ----------
    story += [PageBreak(), p("5. Ingestion Pipeline", H1), hr()]
    story += [p("Each upload flows through five instrumented stages, each timed for traceability:", BODY)]
    story += [bullets([
        "<b>1. Extract</b> — convert the raw file/URL to normalized text (Markdown where structure matters).",
        "<b>2. Chunk</b> — apply the strategy bound to the document type (hierarchical / tabular / whole-image).",
        "<b>3. Embed</b> — generate a 384-dim float32 vector per chunk with BAAI/bge-small-en-v1.5.",
        "<b>4. Quantize</b> — convert each float vector to a binary vector using sign-bit quantization.",
        "<b>5. Store</b> — persist float + binary vectors to the type's table and measure the storage footprint.",
    ])]
    story += [p("Binary quantization &amp; storage savings", H2)]
    story += [p(
        "Sign-bit quantization maps every embedding dimension to a single bit: "
        "<i>bit = 1 if value &gt; 0 else 0</i>. This shrinks each vector ~32× while preserving enough "
        "structure for Hamming distance to act as a reliable nearest-neighbour prefilter.", BODY)]
    story += [table([
        ["Representation", "Formula (384-dim)", "Size per chunk"],
        ["Float32 vector", "384 × 4 bytes", "1536 bytes"],
        ["Binary vector (bit)", "⌈384 / 8⌉ bytes", "48 bytes"],
        ["Compression ratio", "—", "≈ 32×"],
    ], [5.0 * cm, 5.5 * cm, 4.5 * cm])]
    story += [Spacer(1, 0.2 * cm), p(
        "Every ingestion response reports both a <b>logical</b> size (computed from the data) and a "
        "<b>physical</b> size (measured in Postgres via pg_column_size), plus per-stage timings.", BODY)]

    # ---------- 6. Database design ----------
    story += [p("6. Database Design", H1), hr()]
    story += [p(
        "Each document type has its own physical table sharing an identical schema. Storing both the "
        "binary and the full-precision vector in the same row is what makes the hybrid retrieval "
        "lossless: the binary column is a cheap filter, the float column gives exact ranking.", BODY)]
    story += [table([
        ["Column", "Type", "Role"],
        ["id", "UUID (PK)", "Chunk identifier"],
        ["document_id", "UUID", "Groups all chunks from one upload"],
        ["source", "TEXT", "Filename or URL"],
        ["chunk_index", "INT", "Order within the document"],
        ["content", "TEXT", "Chunk text"],
        ["chunk_metadata", "JSONB", "Strategy, breadcrumb, sheet/row info, etc."],
        ["embedding", "vector(384)", "Full-precision float embedding (cosine refine + rerank)"],
        ["embedding_binary", "bit(384)", "Binary-quantized embedding (Hamming prefilter)"],
        ["content/float/binary_bytes", "INT", "Per-chunk storage accounting"],
    ], [4.6 * cm, 3.0 * cm, 7.4 * cm])]

    # ---------- 7. Retrieval ----------
    story += [PageBreak(), p("7. Hybrid Retrieval Pipeline", H1), hr()]
    story += [p(
        "Retrieval combines binary speed with float precision in four stages, each traced in the "
        "API response (candidates in/out and elapsed time):", BODY)]
    story += [table([
        ["Stage", "Operation", "Data used", "Result"],
        ["1 · Prefilter", "Hamming distance", "bit(384)", "Top 100 candidates"],
        ["2 · Refine", "Cosine distance", "vector(384)", "Top 20 candidates"],
        ["3 · Rerank", "Cross-encoder scoring", "chunk text", "Top 5 contexts"],
        ["4 · Generate", "LLM answer + citations", "top contexts", "Final answer"],
    ], [2.8 * cm, 4.2 * cm, 3.2 * cm, 4.8 * cm])]
    story += [Spacer(1, 0.25 * cm), p(
        "Because the precision-sensitive stages (2–3) operate on the retained float vectors and the "
        "original text, binary quantization introduces <b>no precision loss in the final ranking</b> — "
        "it only accelerates the first, coarse filtering step.", BODY)]

    # ---------- 8. Results ----------
    story += [p("8. Implementation Results", H1), hr()]
    story += [p("The system was deployed and verified end-to-end against a live Supabase database:", BODY)]
    story += [bullets([
        "Connected to <b>Supabase PostgreSQL 17.6</b> with <b>pgvector 0.8.0</b> (via the session pooler).",
        "Automatically enabled the vector extension and created all five per-type tables on startup.",
        "Ingested a document end-to-end: extracted → hierarchically chunked → embedded (384-dim) → "
        "binary-quantized → stored, with a full traceability response.",
        "Verified <b>32× storage compression</b> (1536 bytes float → 48 bytes binary per chunk).",
        "Ran the hybrid retrieval pipeline: Hamming prefilter → cosine refine (top 20) → "
        "cross-encoder rerank (top 5), returning Hamming distance, cosine similarity and rerank scores.",
        "Exposed interactive API documentation via Swagger UI at /docs.",
    ])]

    # ---------- 9. How to run ----------
    story += [p("9. How to Run", H1), hr()]
    run = (
        "# 1. Create a Python 3.11/3.12 virtual environment and install deps<br/>"
        "py -3.12 -m venv .venv<br/>"
        ".venv\\Scripts\\activate<br/>"
        "pip install -r requirements.txt<br/><br/>"
        "# 2. Configure .env with the Supabase connection string<br/>"
        "DATABASE_URL=postgresql+psycopg://postgres.&lt;ref&gt;:PASSWORD@...pooler.supabase.com:5432/postgres<br/><br/>"
        "# 3. Start the API (auto-creates pgvector extension + tables)<br/>"
        "uvicorn app.main:app --reload<br/>"
        "# → open http://localhost:8000/docs"
    )
    story += [p(run, CODE)]

    # ---------- 10. Conclusion ----------
    story += [p("10. Conclusion &amp; Future Work", H1), hr()]
    story += [p(
        "The project delivers a production-structured, fully traceable ingestion and retrieval system. "
        "It demonstrates how binary-quantized embeddings deliver large storage and speed savings while a "
        "hybrid pipeline preserves full ranking precision. Future enhancements include adding ANN indexes "
        "(HNSW/IVFFlat) on the vector and bit columns for scale, batch/async ingestion, authentication, "
        "evaluation metrics for retrieval quality, and image embeddings via a multimodal model.", BODY)]

    # ---------- Appendix A: Interview explanation ----------
    story += [PageBreak(), p("Appendix A — How to Explain This Project in an Interview", H1), hr()]
    story += [p("The 30-second pitch", H2)]
    story += [p(
        "<i>\"I built Ingestion-Traceability, a FastAPI service that ingests five types of documents — "
        "PDF, Word, Excel, images and web links — and makes the whole RAG ingestion process "
        "transparent. For each document it shows exactly what chunks were created, the embeddings, the "
        "binary-compressed embeddings, and how much storage they take in the vector database. It is "
        "backed by Supabase Postgres with pgvector, and has a hybrid retrieval pipeline that uses "
        "binary embeddings for speed and float embeddings for precision.\"</i>", BODY)]
    story += [p("The three design decisions to highlight (the &lsquo;why&rsquo;)", H2)]
    story += [bullets([
        "<b>One table &amp; one chunking strategy per document type</b> — a PDF and an Excel sheet have "
        "very different structure. PDF/Word/web pages use hierarchical, heading-aware chunking so each "
        "chunk keeps its section context; Excel uses tabular chunking with headers repeated per row "
        "group; images are OCR&rsquo;d into a single chunk.",
        "<b>Binary quantization</b> — a 384-dim float embedding is 1536 bytes; the sign-bit binary "
        "version is 48 bytes (~32x smaller), and Hamming distance over bits is very fast.",
        "<b>Hybrid pipeline avoids precision loss</b> — both binary and float vectors are stored. "
        "Binary Hamming search narrows to the top 100, exact float cosine refines to top 20, a "
        "cross-encoder reranks to top 5, then the LLM answers. Binary only prefilters; final ranking "
        "uses full precision.",
    ])]
    story += [p(
        "<b>Close on traceability:</b> every ingestion response is fully auditable — each chunk, its "
        "embedding, its binary form, per-chunk byte sizes, the real Postgres storage size, and per-stage "
        "timings.", BODY)]

    # ---------- Appendix B: Q&A ----------
    story += [PageBreak(), p("Appendix B — Likely Interview Questions &amp; Answers", H1), hr()]

    qa_groups = [
        ("Conceptual / RAG", [
            ("What is an embedding and why use it?",
             "A fixed-length vector (384 numbers here) representing the meaning of text. Similar meanings "
             "produce nearby vectors, enabling semantic search instead of keyword matching."),
            ("What is chunking and why is it needed?",
             "Embedding models have a limited context and output one vector per input, so a long document "
             "cannot be a single embedding. Chunking splits it into smaller coherent pieces, each embedded "
             "and retrievable independently. Different document types use different strategies."),
            ("Cosine similarity vs Hamming distance?",
             "Cosine measures the angle between float vectors (precise, heavier). Hamming counts differing "
             "bits between binary vectors (very fast, coarser). Hamming prefilters; cosine refines."),
            ("Explain binary quantization.",
             "For each dimension, value &gt; 0 becomes bit 1, else 0. A 384-float vector becomes 384 bits = "
             "48 bytes. It works because BGE embeddings are normalized and centered near zero, so the sign "
             "carries most directional information."),
            ("Why not store only binary embeddings?",
             "Final ranking needs precision; binary alone loses fine distinctions. Storing both gives speed "
             "from binary and accuracy from float at small extra cost."),
            ("What does the reranker add over cosine?",
             "The embedding model is a bi-encoder (query and document encoded separately, approximate). A "
             "cross-encoder reranker reads query and passage together for true relevance — more accurate but "
             "slower, so it only runs on the top 20."),
        ]),
        ("System Design", [
            ("Why pgvector / Supabase instead of Pinecone?",
             "pgvector keeps vectors next to relational data in one Postgres DB — simpler ops, transactions, "
             "SQL, no extra service. Supabase provides managed Postgres with pgvector 0.8 supporting both "
             "vector (cosine) and bit (Hamming) types the hybrid pipeline needs."),
            ("How does the modular FastAPI structure help?",
             "Separation of concerns: extractors, chunkers, services and routes are independent layers. A new "
             "document type means adding one extractor and one route. It also makes swapping the embedding "
             "model or LLM trivial."),
            ("How would this scale to millions of chunks?",
             "Add ANN indexes — HNSW on the vector column for cosine and on the bit column for Hamming — for "
             "sub-linear search, plus batch ingestion, async embedding workers and connection pooling."),
            ("Why synchronous SQLAlchemy instead of async?",
             "Embedding and reranking are CPU-bound blocking inferences anyway. FastAPI runs sync endpoints in "
             "a threadpool, and sync avoids prepared-statement issues async drivers have with Supabase&rsquo;s "
             "pooler — the more robust choice here."),
        ]),
        ("Practical / Gotcha", [
            ("What is stored per chunk?",
             "ID, document ID, source, chunk index, text, JSON metadata, the float vector(384), the binary "
             "bit(384), and byte-size accounting columns."),
            ("How do you measure storage size?",
             "Logical (computed: content UTF-8 bytes, float = dim x 4, binary = ceil(dim/8)) and physical "
             "(queried via pg_column_size per row plus pg_total_relation_size for the table)."),
            ("What if Tesseract/OCR is not installed?",
             "Ingestion degrades gracefully — it still succeeds and stores the image metadata, recording that "
             "OCR was unavailable, instead of crashing."),
            ("How is the LLM made pluggable?",
             "Provider is config-driven (ollama / openai / anthropic) via LangChain chat models, so switching "
             "is a .env change. If the LLM is unavailable, retrieval still returns ranked contexts."),
            ("Limitations / improvements?",
             "No ANN index yet (fine for thousands, needed for millions); image search uses OCR text not true "
             "image embeddings; no auth/rate limiting; reranker and LLM add latency. Future: HNSW indexes, "
             "multimodal image embeddings, retrieval-quality metrics, async batch ingestion."),
        ]),
    ]

    QStyle = ParagraphStyle("Q", parent=BODY, fontName="Helvetica-Bold", textColor=NAVY, spaceBefore=6, spaceAfter=1)
    AStyle = ParagraphStyle("A", parent=BODY, leftIndent=10, spaceAfter=5)
    n = 1
    for group_title, qas in qa_groups:
        story += [p(group_title, H2)]
        for q, a in qas:
            story += [p(f"Q{n}. {q}", QStyle), p(f"A. {a}", AStyle)]
            n += 1

    SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="Ingestion-Traceability — Project Report",
    ).build(story)
    print(f"Report written to: {OUT}")


if __name__ == "__main__":
    build()
