import json

import numpy as np
import pytest

from llm_pretraining.data.pack_dataset import pack

T = 8  # context length used in these tests


def write_tokenized(directory, files):
    """files: one list of documents per source file; a document is (tokens, text_hash)."""
    for index, documents in enumerate(files):
        tokens = np.concatenate([np.asarray(d[0], dtype=np.uint16) for d in documents])
        tokens.tofile(directory / f"{index:03d}.tokens.bin")
        np.savez(
            directory / f"{index:03d}.docs.npz",
            n_tokens=np.array([len(d[0]) for d in documents], dtype=np.int64),
            text_hash=np.array([d[1] for d in documents], dtype=np.uint64),
        )
    manifest = {"complete": True, "files": [{} for _ in files], "tokenizer": "test"}
    (directory / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def corpus(tmp_path):
    """300 unique documents in 3 files, plus 20 duplicates and 2 containing token 0."""
    rng = np.random.default_rng(1)
    documents = []
    for number in range(300):
        length = int(rng.integers(1, 40))
        # Document number n consists of tokens in [1000 + n] only, so it is recognisable.
        documents.append(([1000 + number] * length, 5000 + number))
    for number in range(20):
        documents.append(documents[number * 3])  # same tokens, same hash
    documents.append(([7, 0, 7], 9001))
    documents.append(([0], 9002))
    shuffled = [documents[i] for i in rng.permutation(len(documents))]
    tokens_dir = tmp_path / "tokens"
    tokens_dir.mkdir()
    write_tokenized(tokens_dir, [shuffled[:100], shuffled[100:250], shuffled[250:]])
    return tokens_dir, shuffled


def read_stream(directory, split, manifest):
    """Join a split's shards back into one stream, removing the shared boundary tokens."""
    pieces = []
    for number, shard in enumerate(manifest["splits"][split]["shards"]):
        tokens = np.fromfile(directory / shard["file"], dtype=np.uint16)
        assert len(tokens) == shard["tokens"] == shard["windows"] * T + 1
        if number > 0:
            assert tokens[0] == pieces[-1][-1]
            tokens = tokens[1:]
        pieces.append(tokens)
    return np.concatenate(pieces)


def run(corpus, output_dir, seed=0):
    tokens_dir, _ = corpus
    return pack(
        tokens_dir,
        output_dir,
        seed=seed,
        validation_tokens=400,
        validation_subset_tokens=80,
        windows_per_shard=50,
        context_length=T,
    )


def test_streams_hold_each_kept_document_once(corpus, tmp_path):
    _, source_documents = corpus
    manifest = run(corpus, tmp_path / "packed")
    assert manifest["documents_in"] == 322
    assert manifest["duplicates_removed"] == 20
    assert manifest["end_of_text_documents_removed"] == 2
    assert manifest["validation_subset_windows"] == 10
    order = np.load(tmp_path / "packed" / "order.npz")

    seen = []
    for split in ("val", "train"):
        details = manifest["splits"][split]
        expected = np.concatenate(
            [np.asarray([0, *source_documents[i][0]], dtype=np.uint16) for i in order[split]]
        )
        assert details["stream_tokens"] == len(expected)
        stream = read_stream(tmp_path / "packed", split, manifest)
        # The shards hold the stream exactly, minus a final partial window.
        assert len(stream) == len(expected) - details["dropped_tail_tokens"]
        assert details["dropped_tail_tokens"] < T + 1
        np.testing.assert_array_equal(stream, expected[: len(stream)])
        seen += [source_documents[i][1] for i in order[split]]

    # Every unique text appears exactly once across the two splits.
    assert sorted(seen) == [5000 + n for n in range(300)]
    assert manifest["splits"]["val"]["stream_tokens"] >= 400
    assert len(manifest["splits"]["train"]["shards"]) > 1


def test_same_seed_same_output_and_different_seed_differs(corpus, tmp_path):
    first = run(corpus, tmp_path / "a")
    second = run(corpus, tmp_path / "b")
    other = run(corpus, tmp_path / "c", seed=1)
    assert first["splits"] == second["splits"]
    assert first["splits"] != other["splits"]


def test_refuses_to_overwrite(corpus, tmp_path):
    run(corpus, tmp_path / "packed")
    with pytest.raises(SystemExit, match="already holds"):
        run(corpus, tmp_path / "packed")
