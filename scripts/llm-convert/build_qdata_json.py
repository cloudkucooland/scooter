#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

DEFAULT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".py",
    ".c",
    ".h",
    ".svelte",
    ".go",
    ".js",
    ".ts",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".sql",
}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
    "build",
    "dist",
    "target",
}


def iter_source_files(root: Path, extensions: set[str]):
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue
        yield path


def extract_chunks(text: str, max_chars: int, overlap: int, max_chunks_per_file: int) -> list[str]:
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [cleaned]

    step = max(1, max_chars - overlap)
    chunks: list[str] = []
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + max_chars].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if len(chunks) >= max_chunks_per_file:
            break
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an rkllm-toolkit calibration JSON file from local text and code files."
    )
    parser.add_argument("src_dir", type=Path, help="Folder containing text and code files")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("data_quant.json"),
        help="Output JSON file path (default: data_quant.json)",
    )
    parser.add_argument(
        "--ext",
        nargs="+",
        default=None,
        help="File extensions to include (e.g., --ext .py .md .txt)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=128,
        help="Maximum number of calibration entries to emit (default: 128)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=2000,
        help="Maximum character length per sample entry (default: 2000)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between consecutive chunks from a long file (default: 200)",
    )
    parser.add_argument(
        "--max-chunks-per-file",
        type=int,
        default=8,
        help="Cap chunks taken from any single large file so one file doesn't dominate (default: 8)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling (default: 42)")
    args = parser.parse_args()

    if not args.src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.src_dir}")

    extensions = (
        {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext}
        if args.ext
        else DEFAULT_EXTENSIONS
    )

    samples: list[str] = []
    files_read = 0

    for path in iter_source_files(args.src_dir, extensions):
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw = path.read_text(encoding="latin-1")
            except Exception:
                continue
        except OSError:
            continue

        chunks = extract_chunks(
            raw,
            max_chars=args.max_chars,
            overlap=args.overlap,
            max_chunks_per_file=args.max_chunks_per_file,
        )
        if chunks:
            files_read += 1
            samples.extend(chunks)

    if not samples:
        raise RuntimeError(f"No usable text/code chunks found under {args.src_dir}")

    rng = random.Random(args.seed)
    if len(samples) > args.max_samples:
        samples = rng.sample(samples, args.max_samples)
    else:
        rng.shuffle(samples)

    payload = [{"input": s} for s in samples]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Read {files_read} files -> wrote {len(payload)} samples to {args.out}")


if __name__ == "__main__":
    main()

