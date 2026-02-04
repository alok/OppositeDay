from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import numpy.typing as npt


Vector = npt.NDArray[np.floating]


@dataclass(frozen=True)
class Neighbor:
    word: str
    similarity: float


class EmbeddingSpace:
    """Minimal interface for a word-embedding space.

    Implementations should use cosine similarity for nearest-neighbor search.
    """

    def contains(self, word: str) -> bool:  # pragma: no cover
        raise NotImplementedError

    def vector(self, word: str) -> Vector:  # pragma: no cover
        raise NotImplementedError

    def nearest(self, vector: Vector, *, top_k: int) -> list[Neighbor]:  # pragma: no cover
        raise NotImplementedError

    def nearest_excluding(
        self,
        vector: Vector,
        *,
        top_k: int,
        exclude: Iterable[str],
    ) -> list[Neighbor]:
        exclude_set = set(exclude)
        neighbors: list[Neighbor] = []
        for candidate in self.nearest(vector, top_k=top_k + len(exclude_set) + 10):
            if candidate.word in exclude_set:
                continue
            neighbors.append(candidate)
            if len(neighbors) >= top_k:
                break
        return neighbors


def reflect_all_axes(vector: Vector) -> Vector:
    """Reflect a vector through the origin (flip the sign of every dimension)."""

    # Always return a fresh array to avoid surprising aliasing.
    return (-vector).copy()


def reflect_about(vector: Vector, origin: Vector) -> Vector:
    """Reflect a vector about a given origin point in embedding space.

    Geometrically, this is a point-reflection through `origin`:

        v' = origin + (-(v - origin)) = 2 * origin - v
    """

    if vector.shape != origin.shape:
        raise ValueError(
            f"vector shape {vector.shape} does not match origin shape {origin.shape}"
        )
    return (2 * origin - vector).copy()


def opposite_candidates(
    word: str,
    embeddings: EmbeddingSpace,
    *,
    top_k: int = 10,
    origin: Vector | None = None,
) -> list[Neighbor]:
    if not embeddings.contains(word):
        raise KeyError(f"'{word}' not in embedding vocabulary")

    v = embeddings.vector(word)
    v_reflected = reflect_all_axes(v) if origin is None else reflect_about(v, origin)
    return embeddings.nearest_excluding(v_reflected, top_k=top_k, exclude=[word])


def opposite_word(
    word: str,
    embeddings: EmbeddingSpace,
    *,
    top_k: int = 10,
    origin: Vector | None = None,
) -> Neighbor:
    candidates = opposite_candidates(word, embeddings, top_k=top_k, origin=origin)
    if not candidates:
        raise RuntimeError(f"No neighbors found for reflected vector of '{word}'")
    return candidates[0]
