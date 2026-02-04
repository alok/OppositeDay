from __future__ import annotations

from oppositeday.core import opposite_candidates
from oppositeday.gensim_space import load_gensim_mean_vector, load_gensim_space


def main() -> None:
    space = load_gensim_space()
    origin_zero = None
    origin_mean = load_gensim_mean_vector()

    for origin_label, origin in [("zero", origin_zero), ("mean", origin_mean)]:
        neighbors = opposite_candidates("meek", space, top_k=10, origin=origin)
        print(f"OppositeDay demo: origin={origin_label}  word='meek'")
        for i, n in enumerate(neighbors, start=1):
            print(f"{i:>2}. {n.word:<20} {n.similarity:>8.4f}")
        print()


if __name__ == "__main__":
    main()
