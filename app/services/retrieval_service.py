"""Hybrid retrieval pipeline.

    query
      -> embed (float32) + binary-quantize
      -> STAGE 1: Hamming prefilter on bit(d) -> top-100 candidates
      -> STAGE 2: exact cosine on vector(d) over those candidates -> top-20
      -> STAGE 3: cross-encoder rerank -> top-5
      -> STAGE 4: LLM answer generation over the reranked contexts

Stage 1 is a cheap, index-friendly binary filter; stages 2-3 use the retained
full-precision vectors and the original text, so the binary quantization adds
no precision loss to the final ranking.
"""
from __future__ import annotations

import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import DocType
from app.core.logging import get_logger
from app.models.chunks import MODEL_BY_DOCTYPE
from app.schemas.retrieval import RetrievalResponse, RetrievedChunk, StageTrace
from app.services import quantization as q
from app.services.embedding_service import get_embedding_service
from app.services.llm_service import get_llm_service
from app.services.reranker import get_reranker

logger = get_logger(__name__)


class RetrievalService:
    def __init__(self) -> None:
        self.embedder = get_embedding_service()
        self.reranker = get_reranker()
        self.llm = get_llm_service()

    def retrieve(
        self,
        db: Session,
        *,
        query: str,
        doc_type: DocType,
        hamming_top_k: int | None = None,
        cosine_top_k: int | None = None,
        rerank_top_k: int | None = None,
        generate_answer: bool = True,
    ) -> RetrievalResponse:
        hamming_k = hamming_top_k or settings.hamming_top_k
        cosine_k = cosine_top_k or settings.cosine_top_k
        rerank_k = rerank_top_k or settings.rerank_top_k
        model = MODEL_BY_DOCTYPE[doc_type]

        t_start = time.perf_counter()
        pipeline: list[StageTrace] = []

        # ---- Embed query ----
        qvec = self.embedder.embed_query(query)
        qbits = q.binary_quantize(qvec)[0]
        qbit_param = q.to_pg_bit(qbits)
        qvec_list = qvec.tolist()

        # ---- STAGE 1: Hamming prefilter (binary) ----
        t1 = time.perf_counter()
        hdist = model.embedding_binary.hamming_distance(qbit_param).label("hamming")
        stage1_rows = db.execute(
            select(model.id, hdist).order_by(hdist).limit(hamming_k)
        ).all()
        candidate_ids = [r.id for r in stage1_rows]
        hamming_by_id = {r.id: float(r.hamming) for r in stage1_rows}
        pipeline.append(
            StageTrace(
                stage="1_hamming_prefilter",
                description="Binary bit(d) Hamming distance prefilter on quantized embeddings.",
                candidates_in=self._table_count(db, model),
                candidates_out=len(candidate_ids),
                elapsed_ms=_ms(t1),
            )
        )

        if not candidate_ids:
            return RetrievalResponse(
                query=query, doc_type=doc_type.value, answer=None, contexts=[],
                pipeline=pipeline, total_ms=round(_ms(t_start), 2),
            )

        # ---- STAGE 2: exact cosine refine (float32) ----
        t2 = time.perf_counter()
        cdist = model.embedding.cosine_distance(qvec_list).label("cosine")
        stage2_rows = db.execute(
            select(
                model.id, model.source, model.chunk_index, model.content,
                model.chunk_metadata, cdist,
            )
            .where(model.id.in_(candidate_ids))
            .order_by(cdist)
            .limit(cosine_k)
        ).all()
        candidates = [
            {
                "id": r.id,
                "source": r.source,
                "chunk_index": r.chunk_index,
                "content": r.content,
                "metadata": r.chunk_metadata or {},
                "hamming_distance": hamming_by_id.get(r.id),
                "cosine_distance": float(r.cosine),
                "cosine_similarity": 1.0 - float(r.cosine),
                "rerank_score": None,
            }
            for r in stage2_rows
        ]
        pipeline.append(
            StageTrace(
                stage="2_cosine_refine",
                description="Exact cosine similarity over full-precision vectors of stage-1 candidates.",
                candidates_in=len(candidate_ids),
                candidates_out=len(candidates),
                elapsed_ms=_ms(t2),
            )
        )

        # ---- STAGE 3: cross-encoder rerank ----
        t3 = time.perf_counter()
        reranked = self.reranker.rerank(query, candidates, rerank_k)
        pipeline.append(
            StageTrace(
                stage="3_cross_encoder_rerank",
                description="Cross-encoder relevance reranking of refined candidates.",
                candidates_in=len(candidates),
                candidates_out=len(reranked),
                elapsed_ms=_ms(t3),
            )
        )

        # ---- STAGE 4: LLM answer ----
        answer = None
        if generate_answer and reranked:
            t4 = time.perf_counter()
            try:
                answer = self.llm.generate(query, reranked)
            except Exception as exc:  # pragma: no cover - provider/runtime dependent
                logger.warning("LLM generation failed: %s", exc)
                answer = f"(LLM generation unavailable: {exc})"
            pipeline.append(
                StageTrace(
                    stage="4_llm_generation",
                    description=f"Answer generated by {settings.llm_provider}:{settings.llm_model}.",
                    candidates_in=len(reranked),
                    candidates_out=1,
                    elapsed_ms=_ms(t4),
                )
            )

        contexts = [RetrievedChunk(**self._clean(c)) for c in reranked]
        return RetrievalResponse(
            query=query,
            doc_type=doc_type.value,
            answer=answer,
            contexts=contexts,
            pipeline=pipeline,
            total_ms=round(_ms(t_start), 2),
        )

    @staticmethod
    def _table_count(db: Session, model) -> int:
        from sqlalchemy import func

        return int(db.execute(select(func.count()).select_from(model)).scalar_one())

    @staticmethod
    def _clean(c: dict) -> dict:
        return {
            "id": c["id"],
            "source": c["source"],
            "chunk_index": c["chunk_index"],
            "content": c["content"],
            "hamming_distance": c.get("hamming_distance"),
            "cosine_distance": c.get("cosine_distance"),
            "cosine_similarity": c.get("cosine_similarity"),
            "rerank_score": c.get("rerank_score"),
            "metadata": c.get("metadata", {}),
        }


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
