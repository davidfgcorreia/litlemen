import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.overlap import overlap_fractions
from data.prepare import DataConfig, build
from data.tokenizer import EOT, EOT_ID, load_tokenizer

ODD = f"Unicode: naïve café 東京 🙂, tabs\tand newlines\n\n and a literal {EOT} inside."


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    texts = [f"Document {i} explains the number {i * 7}." for i in range(400)]
    texts += [ODD, "  document 5   EXPLAINS the number 35. ", texts[6]]
    pq.write_table(pa.table({"text": texts}), root / "raw.parquet", row_group_size=50)
    cfg = DataConfig(
        name="t",
        vocab_size=400,
        tokenizer_docs=300,
        val_one_in=5,
        max_val_overlap=1.0,
        workers=2,
        files=[],
    )
    stats = build(cfg, [root / "raw.parquet"], root / "out")
    tokenizer = load_tokenizer(root / "out" / "tokenizer.json")

    def documents(split):
        tokens = np.fromfile(root / "out" / f"{split}.bin", dtype=np.uint16)
        pieces = np.split(tokens, np.flatnonzero(tokens == EOT_ID) + 1)[:-1]
        return [tokenizer.decode(p[:-1].tolist(), skip_special_tokens=False) for p in pieces]

    return texts, stats, documents("train"), documents("val"), tokenizer, root / "out"


def test_every_distinct_document_survives_exactly_once(dataset):
    texts, stats, train, val, *_ = dataset
    assert sorted(train + val) == sorted(texts[:401])
    assert stats["duplicates"] == 2


def test_both_splits_are_used_and_disjoint(dataset):
    _, _, train, val, *_ = dataset
    assert len(train) > len(val) > 0
    assert not set(train) & set(val)


def test_token_bytes_add_up_to_the_utf8_length(dataset):
    *_, tokenizer, out = dataset
    lengths = np.load(out / "token_bytes.npy")
    assert lengths[tokenizer.encode(ODD).ids].sum() == len(ODD.encode())
    assert lengths[EOT_ID] == 0


def test_overlap_finds_an_edited_copy_but_not_unrelated_text():
    rng = np.random.default_rng(0)
    train = rng.integers(1, 1000, 50_000).astype(np.uint16)
    copy = train[20_000:20_400].copy()
    copy[200] = 1000
    copy[-1] = EOT_ID
    fresh = rng.integers(1, 1000, 400).astype(np.uint16)
    fresh[-1] = EOT_ID
    edited, unrelated = overlap_fractions(train, [copy, fresh])
    assert 0.9 < edited < 1.0
    assert unrelated == 0.0
