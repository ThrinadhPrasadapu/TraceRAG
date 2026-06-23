"""Streamlit demo UI for Ingestion-Traceability.

A visual front-end for the FastAPI backend: upload a document (or a URL), watch
it get chunked, embedded, binary-quantized and stored, and inspect the full
traceability — chunks, embeddings, binary strings, storage savings and timings.
Then run the hybrid retrieval pipeline and see every stage.

Run the API first:   uvicorn app.main:app --reload
Then run this UI:     streamlit run streamlit_app.py
"""
from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Ingestion-Traceability", page_icon="🧬", layout="wide")

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.title("🧬 Ingestion-Traceability")
    st.caption("Traceable RAG ingestion · binary-quantized embeddings · hybrid retrieval")
    api_base = st.text_input("API base URL", value=DEFAULT_API).rstrip("/")

    health = None
    try:
        health = httpx.get(f"{api_base}/health", timeout=5).json()
        st.success("API connected")
        st.json(health, expanded=False)
    except Exception as exc:
        st.error(f"API not reachable.\n\nStart it with:\n`uvicorn app.main:app --reload`\n\n{exc}")

    st.divider()
    st.markdown(
        "**Pipeline**\n\n"
        "1. Extract → 2. Chunk → 3. Embed → 4. Quantize → 5. Store\n\n"
        "**Retrieval**\n\n"
        "Hamming → Cosine → Rerank → LLM"
    )


def humanize(num: int) -> str:
    v = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if v < 1024 or unit == "GB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024
    return f"{v:.1f} GB"


# ----------------------------- Tabs -----------------------------
ingest_tab, retrieve_tab = st.tabs(["📥  Ingest & Trace", "🔎  Hybrid Retrieval"])

# ============================ INGEST ============================
with ingest_tab:
    st.subheader("Ingest a document and inspect every step")

    DOC_CONFIG = {
        "PDF": ("pdf", "/ingest/pdf", ["pdf"]),
        "Word": ("word", "/ingest/word", ["docx", "doc"]),
        "Excel / CSV": ("excel", "/ingest/excel", ["xlsx", "xls", "csv"]),
        "Image": ("image", "/ingest/images", ["png", "jpg", "jpeg", "bmp", "tiff", "webp"]),
        "Link (URL)": ("link", "/ingest/link", None),
    }

    c1, c2 = st.columns([1, 2])
    with c1:
        doc_label = st.selectbox("Document type", list(DOC_CONFIG.keys()))
        include_emb = st.checkbox("Include full embeddings", value=False,
                                  help="Return all 384 dims per chunk (larger response).")
    doc_type, endpoint, exts = DOC_CONFIG[doc_label]

    payload_ready = False
    files = None
    json_body = None
    with c2:
        if exts is None:
            url = st.text_input("URL to ingest", placeholder="https://example.com")
            json_body = {"url": url} if url else None
            payload_ready = bool(url)
        else:
            up = st.file_uploader(f"Upload a {doc_label} file", type=exts)
            if up is not None:
                files = {"file": (up.name, up.getvalue())}
                payload_ready = True

    if st.button("🚀 Ingest", type="primary", disabled=not payload_ready):
        with st.spinner("Extracting → chunking → embedding → quantizing → storing…"):
            try:
                params = {"include_embeddings": str(include_emb).lower()}
                if files:
                    r = httpx.post(f"{api_base}{endpoint}", files=files, params=params, timeout=300)
                else:
                    r = httpx.post(f"{api_base}{endpoint}", json=json_body, params=params, timeout=300)
                r.raise_for_status()
                st.session_state["ingest_result"] = r.json()
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
                st.session_state.pop("ingest_result", None)

    res = st.session_state.get("ingest_result")
    if res:
        st.success(f"Ingested **{res['source']}** as `{res['doc_type']}` "
                   f"using **{res['chunking_strategy']}** chunking.")

        log = res["storage"]["logical"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chunks", res["num_chunks"])
        m2.metric("Float storage", humanize(log["float_embeddings_bytes"]))
        m3.metric("Binary storage", humanize(log["binary_embeddings_bytes"]))
        m4.metric("Compression", f"{log['float_vs_binary_compression_ratio']}×",
                  help="Float bytes ÷ binary bytes")

        t = res["timings"]
        st.caption(
            f"⏱️ extract {t['extraction_ms']:.0f} ms · chunk {t['chunking_ms']:.0f} ms · "
            f"embed {t['embedding_ms']:.0f} ms · store {t['storage_ms']:.0f} ms · "
            f"**total {t['total_ms']:.0f} ms**"
        )

        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**Storage: float vs binary (bytes)**")
            st.bar_chart(pd.DataFrame(
                {"bytes": [log["float_embeddings_bytes"], log["binary_embeddings_bytes"]]},
                index=["float32", "binary"],
            ))
        with cc2:
            st.markdown("**Physical size in Postgres**")
            st.json(res["storage"]["physical"], expanded=False)

        st.divider()
        st.markdown(f"### Chunks ({res['num_chunks']}) — full traceability")
        for ch in res["chunks"]:
            with st.expander(f"Chunk #{ch['chunk_index']} · {ch['content_chars']} chars · "
                             f"float {ch['float_bytes']}B → binary {ch['binary_bytes']}B "
                             f"({ch['compression_ratio']}×)"):
                st.markdown("**Content**")
                st.text(ch["content"][:1500] + ("…" if len(ch["content"]) > 1500 else ""))
                st.markdown(f"**Embedding** (dim={ch['embedding_dim']}, preview of first 12)")
                st.code(", ".join(f"{x:+.4f}" for x in ch["embedding_preview"]), language="text")
                st.markdown("**Binary embedding** (sign-bit quantized)")
                st.code(ch["binary_embedding"][:128] + ("…" if len(ch["binary_embedding"]) > 128 else ""),
                        language="text")
                if ch.get("embedding"):
                    with st.popover("Show full 384-dim vector"):
                        st.json(ch["embedding"])
                if ch.get("metadata"):
                    st.markdown("**Metadata**")
                    st.json(ch["metadata"], expanded=False)

# ============================ RETRIEVE ============================
with retrieve_tab:
    st.subheader("Hybrid retrieval: Hamming → Cosine → Rerank → LLM")

    q = st.text_input("Query", placeholder="What is the refund policy?")
    rc1, rc2, rc3, rc4 = st.columns(4)
    r_type = rc1.selectbox("Search table", ["pdf", "word", "excel", "image", "link"])
    gen = rc2.toggle("Generate LLM answer", value=False,
                     help="Needs the configured LLM provider available (e.g. Ollama running).")
    ham_k = rc3.number_input("Hamming top-k", 1, 1000, 100)
    cos_k = rc4.number_input("Cosine top-k", 1, 500, 20)

    if st.button("🔎 Retrieve", type="primary", disabled=not q):
        with st.spinner("Running hybrid pipeline…"):
            try:
                body = {
                    "query": q, "doc_type": r_type, "generate_answer": gen,
                    "hamming_top_k": int(ham_k), "cosine_top_k": int(cos_k),
                }
                r = httpx.post(f"{api_base}/retrieve", json=body, timeout=300)
                r.raise_for_status()
                st.session_state["retrieve_result"] = r.json()
            except Exception as exc:
                st.error(f"Retrieval failed: {exc}")
                st.session_state.pop("retrieve_result", None)

    rr = st.session_state.get("retrieve_result")
    if rr:
        if rr.get("answer"):
            st.markdown("### 💬 Answer")
            st.info(rr["answer"])

        st.markdown("### 🔬 Pipeline trace")
        if rr["pipeline"]:
            df = pd.DataFrame(rr["pipeline"])[
                ["stage", "candidates_in", "candidates_out", "elapsed_ms"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"Total: {rr['total_ms']:.0f} ms")

        st.markdown(f"### 📄 Retrieved contexts ({len(rr['contexts'])})")
        for i, c in enumerate(rr["contexts"], 1):
            sim = c.get("cosine_similarity")
            rk = c.get("rerank_score")
            ham = c.get("hamming_distance")
            with st.expander(f"[{i}] {c['source']} · chunk #{c['chunk_index']} · "
                             f"sim={sim:.3f} · rerank={rk:.2f}" if sim is not None else f"[{i}] {c['source']}"):
                a, b, d = st.columns(3)
                a.metric("Hamming", f"{ham:.0f}" if ham is not None else "—")
                b.metric("Cosine sim", f"{sim:.3f}" if sim is not None else "—")
                d.metric("Rerank", f"{rk:.2f}" if rk is not None else "—")
                st.text(c["content"][:1500] + ("…" if len(c["content"]) > 1500 else ""))
    else:
        st.caption("Tip: ingest some documents first, then query the matching table.")
