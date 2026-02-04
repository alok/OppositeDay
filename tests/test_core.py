from __future__ import annotations

import numpy as np
import pytest

from oppositeday.core import EmbeddingSpace, opposite_candidates, reflect_all_axes


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class ToySpace(EmbeddingSpace):
    def __init__(self, vectors: dict[str, np.ndarray]):
        self._vectors = {k: np.asarray(v, dtype=float) for k, v in vectors.items()}

    def contains(self, word: str) -> bool:
        return word in self._vectors

    def vector(self, word: str) -> np.ndarray:
        return self._vectors[word]

    def nearest(self, vector: np.ndarray, *, top_k: int):
        scores = [
            (word, _cosine_similarity(vector, v)) for word, v in self._vectors.items()
        ]
        scores.sort(key=lambda t: t[1], reverse=True)
        from oppositeday.core import Neighbor

        return [Neighbor(word=w, similarity=float(sim)) for w, sim in scores[:top_k]]


def test_reflect_all_axes_negates_and_copies():
    v = np.array([1.0, -2.0, 3.0])
    reflected = reflect_all_axes(v)

    assert np.allclose(reflected, np.array([-1.0, 2.0, -3.0]))
    assert reflected is not v


def test_opposite_candidates_toy_meek_to_bold():
    space = ToySpace(
        {
            "meek": np.array([1.0, 0.0]),
            "bold": np.array([-1.0, 0.0]),
            "shy": np.array([0.8, 0.2]),
            "brave": np.array([-0.8, 0.2]),
        }
    )

    neighbors = opposite_candidates("meek", space, top_k=3)
    assert neighbors[0].word == "bold"
    assert all(n.word != "meek" for n in neighbors)


def test_opposite_candidates_unknown_word_raises():
    space = ToySpace({"meek": np.array([1.0, 0.0])})
    with pytest.raises(KeyError):
        opposite_candidates("missing", space)
