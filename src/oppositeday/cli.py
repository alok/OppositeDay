from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from oppositeday.core import Neighbor, opposite_candidates
from oppositeday.gensim_space import (
    DEFAULT_MODEL,
    load_gensim_mean_vector,
    load_gensim_space,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oppositeday",
        description=(
            "Reflect a word vector across all axes (v -> -v) and back-project to the nearest words."
        ),
    )
    parser.add_argument("word", help="Word to invert in embedding space (e.g. 'meek').")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"gensim-data model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of nearest words to show for the reflected vector.",
    )
    parser.add_argument(
        "--origin",
        choices=["zero", "mean"],
        default="zero",
        help=(
            "Origin for reflection: 'zero' uses v'=-v; 'mean' uses v'=2μ - v "
            "(μ = mean embedding vector)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON to stdout.",
    )
    return parser


def _format_neighbors(neighbors: list[Neighbor]) -> str:
    lines: list[str] = []
    for i, n in enumerate(neighbors, start=1):
        lines.append(f"{i:>2}. {n.word:<20} {n.similarity:>8.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    space = load_gensim_space(args.model)

    word = args.word
    if not space.contains(word) and space.contains(word.lower()):
        word = word.lower()

    origin_vector = None
    if args.origin == "mean":
        origin_vector = load_gensim_mean_vector(args.model)

    try:
        neighbors = opposite_candidates(word, space, top_k=args.top_k, origin=origin_vector)
    except KeyError as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(2) from e

    if args.json:
        payload = {
            "word": word,
            "model": args.model,
            "top_k": args.top_k,
            "origin": args.origin,
            "neighbors": [asdict(n) for n in neighbors],
            "opposite": asdict(neighbors[0]) if neighbors else None,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"word:  {word}")
    print(f"model: {args.model}")
    print(f"origin: {args.origin}")
    if neighbors:
        print(f"opposite (top-1): {neighbors[0].word}  (sim={neighbors[0].similarity:.4f})")
    print()
    print(_format_neighbors(neighbors))
