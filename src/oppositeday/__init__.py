def main() -> None:
    # Lazy import so `import oppositeday` doesn't pull in argparse / heavy deps.
    from oppositeday.cli import main as _main

    _main()


__all__ = ["main"]
