"""Find held-out documents whose text mostly appears in the training set."""

import numpy as np

from data.tokenizer import EOT_ID

NGRAM = 16
CHUNK = 1 << 24
FILTER_BITS = 28


def ngram_hashes(tokens: np.ndarray) -> np.ndarray:
    """Hash of the NGRAM tokens starting at each position."""
    multipliers = np.random.default_rng(0).integers(1, 1 << 63, NGRAM, dtype=np.uint64) | 1
    count = max(0, len(tokens) - NGRAM + 1)
    hashes = np.zeros(count, dtype=np.uint64)
    for offset, multiplier in enumerate(multipliers):
        hashes += (tokens[offset : offset + count].astype(np.uint64) + 1) * multiplier
    return hashes ^ (hashes >> np.uint64(32))


def split_documents(tokens: np.ndarray) -> list[np.ndarray]:
    """Documents of a token file, each ending with its EOT."""
    return np.split(tokens, np.flatnonzero(tokens == EOT_ID) + 1)[:-1]


def overlap_fractions(train: np.ndarray, documents: list[np.ndarray]) -> np.ndarray:
    """For each document, the share of its n-grams that also occur in `train`."""
    per_document = [np.unique(ngram_hashes(d[:-1])) for d in documents]
    wanted = np.unique(np.concatenate(per_document))
    mask = np.uint64((1 << FILTER_BITS) - 1)
    maybe = np.zeros(1 << FILTER_BITS, dtype=bool)
    maybe[wanted & mask] = True

    found = np.zeros(len(wanted), dtype=bool)
    for start in range(0, len(train), CHUNK):
        hashes = ngram_hashes(train[start : start + CHUNK + NGRAM - 1])
        hashes = hashes[maybe[hashes & mask]]
        found |= np.isin(wanted, hashes)
    return np.array(
        [found[np.searchsorted(wanted, h)].mean() if len(h) else 0.0 for h in per_document]
    )
