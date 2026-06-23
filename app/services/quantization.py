"""Binary quantization of float embeddings.

Strategy: **sign-bit quantization** — the standard binary quantization for
cosine/IP-trained embeddings. Each dimension maps to 1 bit::

    bit_i = 1 if value_i > 0 else 0

The Hamming distance between two sign-bit vectors is a fast, monotonic proxy
for cosine distance, which is why it works as the stage-1 prefilter. The exact
float vectors are retained separately for the precision-sensitive refine/rerank
stages, so there is no precision loss where it matters.

Storage footprint:
    float32 vector : dim * 4 bytes
    binary  vector : ceil(dim / 8) bytes  (~32x smaller)
"""
from __future__ import annotations

import numpy as np


def binary_quantize(vectors: np.ndarray) -> np.ndarray:
    """Return a (n, dim) uint8 array of 0/1 bits from float embeddings."""
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    return (vectors > 0).astype(np.uint8)


def bits_to_string(bits: np.ndarray) -> str:
    """Render a 1-D bit array as a pgvector ``bit`` literal string of '0'/'1'."""
    return "".join("1" if b else "0" for b in bits.tolist())


def packed_bytes(bits: np.ndarray) -> int:
    """Number of bytes the bit vector occupies when bit-packed (ceil(dim/8))."""
    return int(np.packbits(bits).nbytes)


def float_bytes(dim: int, dtype: np.dtype | type = np.float32) -> int:
    """Number of bytes a single full-precision vector occupies."""
    return dim * np.dtype(dtype).itemsize


def to_pg_bit(bits: np.ndarray):
    """Best-effort conversion to a pgvector ``Bit`` instance, falling back to a
    bit-string (both are accepted by the pgvector SQLAlchemy ``BIT`` type)."""
    try:
        from pgvector import Bit

        return Bit(bits.astype(bool))
    except Exception:  # pragma: no cover - older pgvector
        return bits_to_string(bits)
