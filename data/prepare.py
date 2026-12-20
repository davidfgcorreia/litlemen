"""Download text, train the tokenizer, and write token files.

uv run python -m data.prepare configs/data.toml
"""

import hashlib
import itertools
import json
import multiprocessing as mp
import sys
import tomllib
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from data.overlap import overlap_fractions, split_documents
from data.tokenizer import EOT_ID, load_tokenizer, token_byte_lengths, train_tokenizer

CACHE = Path(__file__).parent / "cache"


@dataclass(frozen=True)
class DataConfig:
    name: str
    vocab_size: int
    tokenizer_docs: int
    val_one_in: int
    max_val_overlap: float
    workers: int
    files: list[dict[str, str]]


def document_key(text: str) -> int:
    """Hash that ignores case and spacing, so trivial variants count as one document."""
    normal = " ".join(text.lower().split())
    return int.from_bytes(hashlib.blake2b(normal.encode(), digest_size=8).digest())


def download(url: str, sha256: str) -> Path:
    path = CACHE / "raw" / f"{sha256[:16]}.parquet"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 22):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"checksum mismatch for {url}")
    partial.rename(path)
    return path


def read_texts(path: Path, row_group: int) -> list[str]:
    return pq.ParquetFile(path).read_row_group(row_group, columns=["text"])["text"].to_pylist()


def training_texts(groups: list[tuple[Path, int]], val_one_in: int) -> Iterator[str]:
    for path, group in groups:
        for text in read_texts(path, group):
            if document_key(text) % val_one_in:
                yield text


def encode_group(job: tuple[Path, int, Path]) -> tuple[list[int], list[np.ndarray]]:
    path, group, tokenizer_path = job
    tokenizer = load_tokenizer(tokenizer_path)
    texts = read_texts(path, group)
    tokens = [np.array([*tokenizer.encode(t).ids, EOT_ID], dtype=np.uint16) for t in texts]
    return [document_key(t) for t in texts], tokens


def remove_leaked_documents(out: Path, max_overlap: float) -> dict[str, int]:
    """Rewrite val.bin without the documents that mostly repeat training text."""
    train = np.memmap(out / "train.bin", dtype=np.uint16, mode="r")
    documents = split_documents(np.fromfile(out / "val.bin", dtype=np.uint16))
    leaked = overlap_fractions(train, documents) > max_overlap
    kept = np.concatenate([d for d, bad in zip(documents, leaked, strict=True) if not bad])
    kept.tofile(out / "val.bin")
    return {
        "val_documents": int((~leaked).sum()),
        "val_documents_leaked": int(leaked.sum()),
        "val_tokens": len(kept),
    }


def build(cfg: DataConfig, paths: list[Path], out: Path) -> dict[str, int]:
    """Write train.bin, val.bin, tokenizer.json and token_bytes.npy to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    groups = [(p, g) for p in paths for g in range(pq.ParquetFile(p).num_row_groups)]

    tokenizer_path = out / "tokenizer.json"
    sample = itertools.islice(training_texts(groups, cfg.val_one_in), cfg.tokenizer_docs)
    tokenizer = train_tokenizer(sample, cfg.vocab_size)
    tokenizer.save(str(tokenizer_path))
    np.save(out / "token_bytes.npy", token_byte_lengths(tokenizer))

    stats = {"documents": 0, "duplicates": 0, "train_tokens": 0, "val_tokens": 0}
    seen: set[int] = set()
    jobs = [(path, group, tokenizer_path) for path, group in groups]
    with (
        open(out / "train.bin", "wb") as train,
        open(out / "val.bin", "wb") as val,
        mp.get_context("spawn").Pool(cfg.workers) as pool,
    ):
        for keys, documents in pool.imap(encode_group, jobs):
            for key, tokens in zip(keys, documents, strict=True):
                stats["documents"] += 1
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
                is_val = key % cfg.val_one_in == 0
                (val if is_val else train).write(tokens.tobytes())
                stats["val_tokens" if is_val else "train_tokens"] += len(tokens)
    stats |= remove_leaked_documents(out, cfg.max_val_overlap)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    with open(sys.argv[1], "rb") as f:
        cfg = DataConfig(**tomllib.load(f))
    paths = [download(**file) for file in cfg.files]
    print(json.dumps(build(cfg, paths, CACHE / cfg.name), indent=2))


if __name__ == "__main__":
    main()
