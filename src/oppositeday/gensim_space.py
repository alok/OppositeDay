from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import gensim.downloader as api
import numpy as np
from gensim.models.keyedvectors import KeyedVectors

from oppositeday.core import EmbeddingSpace, Neighbor, Vector


DEFAULT_MODEL = "glove-wiki-gigaword-50"


@dataclass(frozen=True)
class GensimSpace(EmbeddingSpace):
    kv: KeyedVectors

    def contains(self, word: str) -> bool:
        return word in self.kv.key_to_index

    def vector(self, word: str) -> Vector:
        return np.asarray(self.kv.get_vector(word))

    def nearest(self, vector: Vector, *, top_k: int) -> list[Neighbor]:
        # gensim returns (word, similarity) pairs.
        matches = self.kv.similar_by_vector(np.asarray(vector), topn=top_k)
        return [Neighbor(word=w, similarity=float(sim)) for (w, sim) in matches]


@lru_cache(maxsize=4)
def load_gensim_kv(model_name: str = DEFAULT_MODEL) -> KeyedVectors:
    kv = api.load(model_name)
    if not isinstance(kv, KeyedVectors):  # defensive, since gensim has multiple return types
        raise TypeError(f"Expected KeyedVectors from gensim downloader, got {type(kv)}")

    # Precompute norms for fast cosine queries.
    kv.fill_norms(force=True)
    return kv


@lru_cache(maxsize=4)
def load_gensim_space(model_name: str = DEFAULT_MODEL) -> GensimSpace:
    return GensimSpace(kv=load_gensim_kv(model_name))


@lru_cache(maxsize=4)
def load_gensim_mean_vector(model_name: str = DEFAULT_MODEL) -> Vector:
    kv = load_gensim_kv(model_name)
    return np.mean(kv.vectors, axis=0, dtype=np.float32)
