from __future__ import annotations

from oppositeday.core import opposite_candidates
from oppositeday.gensim_space import load_gensim_space


def main() -> None:
    space = load_gensim_space()
    neighbors = opposite_candidates("meek", space, top_k=10)

    print("OppositeDay demo: 'meek' -> reflect(v) -> nearest words")
    for i, n in enumerate(neighbors, start=1):
        print(f"{i:>2}. {n.word:<20} {n.similarity:>8.4f}")


if __name__ == "__main__":
    main()
