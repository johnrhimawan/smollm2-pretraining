"""Turn per-document tokens into the training and validation token streams.

Reads the output of ``tokenize_documents`` and applies, in order:

1. Drop exact duplicates (same ``text_hash``), keeping the first occurrence.
2. Drop documents whose tokens contain the end-of-text ID. We tokenized without
   adding special tokens, so these are documents whose text contains the literal
   string ``<|endoftext|>``. Afterwards that ID only ever marks a document start.
3. Shuffle the remaining documents once with a fixed seed.
4. Take documents from the front of the shuffled order until they hold the
   requested number of validation tokens. The rest are training documents.
5. Write each split as one stream: for every document, the end-of-text ID
   followed by the document's tokens.

A stream is cut into shards of ``windows_per_shard`` context windows. Each
shard holds ``windows * context_length + 1`` tokens: its last token is also the
first token of the next shard, so every window has a target for its final
position. Window ``k`` of a shard is ``tokens[k*T : k*T + T + 1]``; the first
``T`` tokens are inputs and the last ``T`` are targets. A stream's final
partial window is dropped.

The source token files are read into memory (about 20 GB for the 10BT sample).

Several tokenized directories can be packed together; their documents are
numbered in the order the directories are given, so on a duplicate the copy in
the earliest directory is kept. With ``validation_from``, the validation
documents are those of an existing packed dataset built from the first
directory instead of a fresh draw. That is how a corpus is enlarged while
keeping the validation set, and so the validation loss, comparable: new
documents that repeat a validation document are dropped as duplicates.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from llm_pretraining.model import CONTEXT_LENGTH, END_OF_TEXT_ID


class StreamWriter:
    """Accumulate a token stream and write it out as fixed-size shards."""

    def __init__(self, directory: Path, prefix: str, windows_per_shard: int, context_length: int):
        self.directory = directory
        self.prefix = prefix
        self.context_length = context_length
        self.buffer = np.empty(windows_per_shard * context_length + 1, dtype=np.uint16)
        self.fill = 0
        self.shards: list[dict] = []
        self.dropped_tokens = 0

    def add(self, tokens: np.ndarray) -> None:
        start = 0
        while start < len(tokens):
            take = min(len(tokens) - start, len(self.buffer) - self.fill)
            self.buffer[self.fill : self.fill + take] = tokens[start : start + take]
            self.fill += take
            start += take
            if self.fill == len(self.buffer):
                self._write(self.buffer)
                # The next shard starts with this shard's last token.
                self.buffer[0] = self.buffer[-1]
                self.fill = 1

    def close(self) -> None:
        windows = (self.fill - 1) // self.context_length if self.fill else 0
        kept = windows * self.context_length + 1 if windows else 0
        # A buffer holding only the carried-over token has nothing new in it.
        new_tokens = self.fill - 1 if self.shards else self.fill
        if windows:
            self._write(self.buffer[:kept])
            self.dropped_tokens = self.fill - kept
        else:
            self.dropped_tokens = max(new_tokens, 0)
        self.fill = 0

    def _write(self, tokens: np.ndarray) -> None:
        name = f"{self.prefix}_{len(self.shards):04d}.bin"
        temporary = self.directory / (name + ".tmp")
        tokens.tofile(temporary)
        temporary.rename(self.directory / name)
        self.shards.append(
            {
                "file": name,
                "tokens": len(tokens),
                "windows": (len(tokens) - 1) // self.context_length,
                "blake2b": hashlib.blake2b(tokens.tobytes(), digest_size=16).hexdigest(),
            }
        )


def load_documents(
    tokens_dirs: list[Path],
) -> tuple[list[Path], np.ndarray, np.ndarray, np.ndarray]:
    """Return the token files and, per document: file index, token count, text hash."""
    token_files = []
    for tokens_dir in tokens_dirs:
        source = json.loads((tokens_dir / "manifest.json").read_text())
        if not source.get("complete"):
            raise SystemExit(f"{tokens_dir} is not a complete tokenization")
        found = sorted(tokens_dir.glob("*.tokens.bin"))
        if len(found) != len(source["files"]):
            raise SystemExit(f"expected {len(source['files'])} token files, found {len(found)}")
        token_files += found
    file_index, lengths, hashes = [], [], []
    for index, token_file in enumerate(token_files):
        with np.load(
            token_file.with_name(token_file.name.replace(".tokens.bin", ".docs.npz"))
        ) as d:
            lengths.append(d["n_tokens"])
            hashes.append(d["text_hash"])
        file_index.append(np.full(len(lengths[-1]), index, dtype=np.int32))
    return token_files, np.concatenate(file_index), np.concatenate(lengths), np.concatenate(hashes)


def pack(
    tokens_dir: Path | list[Path],
    output_dir: Path,
    seed: int,
    validation_tokens: int,
    validation_subset_tokens: int,
    windows_per_shard: int,
    context_length: int = CONTEXT_LENGTH,
    validation_from: Path | None = None,
) -> dict:
    tokens_dirs = tokens_dir if isinstance(tokens_dir, list) else [tokens_dir]
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "manifest.json").exists():
        raise SystemExit(f"{output_dir} already holds a packed dataset; choose another directory")

    token_files, file_index, lengths, hashes = load_documents(tokens_dirs)
    n_documents = len(lengths)
    # Offset of each document inside its own token file.
    offsets = np.zeros(n_documents, dtype=np.int64)
    for index in range(len(token_files)):
        in_file = file_index == index
        offsets[in_file] = np.cumsum(lengths[in_file]) - lengths[in_file]

    tokens = []
    has_end_of_text = np.zeros(n_documents, dtype=bool)
    for index, token_file in enumerate(token_files):
        data = np.fromfile(token_file, dtype=np.uint16)
        in_file = np.flatnonzero(file_index == index)
        if len(data) != lengths[in_file].sum():
            raise SystemExit(f"{token_file} does not match its document lengths")
        positions = np.flatnonzero(data == END_OF_TEXT_ID)
        has_end_of_text[in_file[np.searchsorted(offsets[in_file], positions, side="right") - 1]] = (
            True
        )
        tokens.append(data)
        print(f"loaded {token_file.name}: {len(data):,} tokens", flush=True)

    first_occurrence = np.zeros(n_documents, dtype=bool)
    first_occurrence[np.unique(hashes, return_index=True)[1]] = True
    kept = np.flatnonzero(first_occurrence & ~has_end_of_text)

    if validation_from is None:
        order = kept[np.random.default_rng(seed).permutation(len(kept))]
        # Each document contributes its tokens plus one separator.
        cumulative = np.cumsum(lengths[order] + 1)
        n_validation = int(np.searchsorted(cumulative, validation_tokens, side="left")) + 1
        splits = {"val": order[:n_validation], "train": order[n_validation:]}
    else:
        earlier = json.loads((validation_from / "manifest.json").read_text())
        if earlier["source_tokens_dir"] != str(tokens_dirs[0]):
            raise SystemExit(f"{validation_from} was not packed from {tokens_dirs[0]}")
        with np.load(validation_from / "order.npz") as saved:
            validation = saved["val"]
        if not np.isin(validation, kept).all():
            raise SystemExit("some earlier validation documents are no longer kept")
        training = kept[~np.isin(kept, validation)]
        training = training[np.random.default_rng(seed).permutation(len(training))]
        splits = {"val": validation, "train": training}

    separator = np.array([END_OF_TEXT_ID], dtype=np.uint16)
    manifest_splits = {}
    for split, documents in splits.items():
        writer = StreamWriter(output_dir, split, windows_per_shard, context_length)
        for document in documents:
            start = offsets[document]
            writer.add(separator)
            writer.add(tokens[file_index[document]][start : start + lengths[document]])
        writer.close()
        manifest_splits[split] = {
            "documents": len(documents),
            "document_tokens": int(lengths[documents].sum()),
            "stream_tokens": int((lengths[documents] + 1).sum()),
            "dropped_tail_tokens": int(writer.dropped_tokens),
            "windows": sum(shard["windows"] for shard in writer.shards),
            "shards": writer.shards,
        }
        print(f"{split}: {len(documents):,} documents, {len(writer.shards)} shards", flush=True)

    # Which source document sits where: row i of each array is the i-th document
    # of that split's stream, as an index into the tokenized documents in file order.
    np.savez(output_dir / "order.npz", val=splits["val"], train=splits["train"])

    sources = [json.loads((d / "manifest.json").read_text()) for d in tokens_dirs]
    manifest = {
        "source": {key: sources[0][key] for key in sources[0] if key != "files"},
        "source_tokens_dir": str(tokens_dirs[0]),
        "additional_sources": [
            {"tokens_dir": str(d), **{key: s[key] for key in s if key != "files"}}
            for d, s in zip(tokens_dirs[1:], sources[1:], strict=True)
        ],
        "validation_from": str(validation_from) if validation_from else None,
        "seed": seed,
        "context_length": context_length,
        "windows_per_shard": windows_per_shard,
        "token_dtype": "uint16",
        "separator_id": END_OF_TEXT_ID,
        "separator_position": "before each document",
        "documents_in": n_documents,
        "duplicates_removed": int((~first_occurrence).sum()),
        "end_of_text_documents_removed": int((has_end_of_text & first_occurrence).sum()),
        "validation_tokens_requested": validation_tokens,
        # The frequent-evaluation subset is the first windows of the validation stream.
        "validation_subset_windows": validation_subset_tokens // context_length,
        "splits": manifest_splits,
        "seconds": round(time.time() - started, 1),
        "complete": True,
    }
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=1))
    temporary.rename(output_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens-dir", type=Path, required=True, nargs="+")
    parser.add_argument(
        "--validation-from",
        type=Path,
        help="packed dataset, built from the first tokens directory, whose validation set to keep",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-tokens", type=int, default=10_000_000)
    parser.add_argument("--validation-subset-tokens", type=int, default=1_000_000)
    # 48,828 windows of 2,048 tokens is just under 100 million tokens (200 MB) per shard.
    parser.add_argument("--windows-per-shard", type=int, default=48_828)
    args = parser.parse_args()
    manifest = pack(
        args.tokens_dir,
        args.output_dir,
        args.seed,
        args.validation_tokens,
        args.validation_subset_tokens,
        args.windows_per_shard,
        validation_from=args.validation_from,
    )
    summary = {key: value for key, value in manifest.items() if key != "splits"}
    for split, details in manifest["splits"].items():
        summary[split] = {key: value for key, value in details.items() if key != "shards"}
        summary[split]["shards"] = len(details["shards"])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
