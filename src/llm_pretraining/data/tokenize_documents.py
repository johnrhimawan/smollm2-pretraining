"""Tokenize the raw parquet files once, keeping every document's tokens.

For each source file ``NNN_00000.parquet`` (or ``NNN_MMMMM.parquet``, named
``NNN_MMMMM`` in the output) this writes, in the original document
order:

* ``NNN.tokens.bin``  -- all token IDs as one flat ``uint16`` array, with no
  separator or special tokens (those are a packing decision made later);
* ``NNN.docs.npz``    -- per-document arrays: ``n_tokens``, ``n_chars``,
  ``n_bytes`` (UTF-8) and ``text_hash`` (64-bit BLAKE2b of the text, used to
  find exact duplicates);
* ``NNN.vocab.npy``   -- how often each of the vocabulary's token IDs occurs.

Shuffling, the validation split and packing into training shards all read this
output, so tokenization never has to be repeated. Files are written under a
temporary name and renamed when complete, so a killed run can simply be
restarted and will skip the files that are already done.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from llm_pretraining.model import TOKENIZER_NAME, TOKENIZER_REVISION, VOCAB_SIZE


def load_tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION)


def tokenize_file(job: tuple[Path, Path, int | None]) -> dict:
    source, output_dir, max_row_groups = job
    # 10BT files are NNN_00000.parquet; 100BT has several files per NNN.
    stem = source.stem.removesuffix("_00000")
    summary_path = output_dir / f"{stem}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())

    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # one process per file instead
    tokenizer = load_tokenizer()
    parquet = pq.ParquetFile(source)
    n_row_groups = parquet.metadata.num_row_groups
    if max_row_groups is not None:
        n_row_groups = min(n_row_groups, max_row_groups)

    vocab_counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    n_tokens, n_chars, n_bytes, hashes = [], [], [], []
    tokens_tmp = output_dir / f"{stem}.tokens.bin.tmp"
    start = time.time()
    with open(tokens_tmp, "wb") as tokens_file:
        for group in range(n_row_groups):
            texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            for text, ids in zip(texts, encoded, strict=True):
                array = np.asarray(ids, dtype=np.uint16)
                tokens_file.write(array.tobytes())
                vocab_counts += np.bincount(array, minlength=VOCAB_SIZE)
                raw = text.encode("utf-8")
                n_tokens.append(len(ids))
                n_chars.append(len(text))
                n_bytes.append(len(raw))
                hashes.append(
                    int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
                )

    docs_tmp = output_dir / f"{stem}.docs.tmp.npz"
    np.savez(
        docs_tmp,
        n_tokens=np.asarray(n_tokens, dtype=np.int64),
        n_chars=np.asarray(n_chars, dtype=np.int64),
        n_bytes=np.asarray(n_bytes, dtype=np.int64),
        text_hash=np.asarray(hashes, dtype=np.uint64),
    )
    vocab_tmp = output_dir / f"{stem}.vocab.tmp.npy"
    np.save(vocab_tmp, vocab_counts)

    summary = {
        "source": source.name,
        "documents": len(n_tokens),
        "tokens": int(sum(n_tokens)),
        "row_groups": n_row_groups,
        "seconds": round(time.time() - start, 1),
    }
    assert tokens_tmp.stat().st_size == 2 * summary["tokens"]
    tokens_tmp.rename(output_dir / f"{stem}.tokens.bin")
    docs_tmp.rename(output_dir / f"{stem}.docs.npz")
    vocab_tmp.rename(output_dir / f"{stem}.vocab.npy")
    summary_tmp = output_dir / f"{stem}.json.tmp"
    summary_tmp.write_text(json.dumps(summary))
    summary_tmp.rename(summary_path)  # written last: marks the file as complete
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--subset", default="sample/10BT", help="recorded in the manifest")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument(
        "--max-row-groups",
        type=int,
        default=None,
        help="tokenize only the first N row groups of each file (for testing)",
    )
    args = parser.parse_args()

    assert VOCAB_SIZE <= 2**16, "token IDs must fit uint16"
    assert len(load_tokenizer()) == VOCAB_SIZE  # also warms the cache before forking
    sources = sorted(args.input_dir.glob("*.parquet"))
    assert sources, f"no parquet files in {args.input_dir}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(source, args.output_dir, args.max_row_groups) for source in sources]
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        files = []
        for summary in pool.imap(tokenize_file, jobs):
            print(json.dumps(summary), flush=True)
            files.append(summary)

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "dataset_revision": args.dataset_revision,
        "subset": args.subset,
        "tokenizer": TOKENIZER_NAME,
        "tokenizer_revision": TOKENIZER_REVISION,
        "special_tokens_added": False,
        "token_dtype": "uint16",
        "complete": args.max_row_groups is None,
        "documents": sum(f["documents"] for f in files),
        "tokens": sum(f["tokens"] for f in files),
        "files": files,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"total: {manifest['documents']:,} documents, {manifest['tokens']:,} tokens")


if __name__ == "__main__":
    main()
