"""Analyse the tokenized FineWeb-Edu 10BT sample for the report's Data section.

Reads the metadata columns of the raw parquet files and the per-document output
of ``llm_pretraining.data.tokenize_documents``, and writes:

* ``paper/tables/data_numbers.tex``  -- every number quoted in the text, as macros;
* ``paper/tables/data_*.tex``        -- table bodies;
* ``paper/figures/data_*.pdf``       -- figures;
* ``<tokens-dir>/analysis.json``     -- the same statistics, machine-readable.

Run from the repo root:  python scripts/analyze_data.py
"""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tldextract

from llm_pretraining.data.tokenize_documents import load_tokenizer
from llm_pretraining.model import CONTEXT_LENGTH, VOCAB_SIZE

BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
METADATA_COLUMNS = ["dump", "url", "language_score", "token_count", "score", "int_score"]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 9,
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
    }
)


def load(raw_dir: Path, tokens_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per document, in source order, plus the vocabulary histogram."""
    frames, vocab = [], np.zeros(VOCAB_SIZE, dtype=np.int64)
    for source in sorted(raw_dir.glob("*.parquet")):
        stem = source.name.split("_")[0]
        frame = pq.read_table(source, columns=METADATA_COLUMNS).to_pandas()
        docs = np.load(tokens_dir / f"{stem}.docs.npz")
        assert len(docs["n_tokens"]) == len(frame), f"{stem}: document count mismatch"
        for key in docs.files:
            frame[key] = docs[key]
        frames.append(frame)
        vocab += np.load(tokens_dir / f"{stem}.vocab.npy")
    documents = pd.concat(frames, ignore_index=True)
    assert vocab.sum() == documents["n_tokens"].sum()
    return documents, vocab


def add_site_columns(documents: pd.DataFrame) -> None:
    """Registered domain (e.g. ``wikipedia.org``) and public suffix of each URL."""
    extract = tldextract.TLDExtract(suffix_list_urls=())  # bundled list: no network
    hosts = documents["url"].map(lambda url: (urlsplit(url).hostname or "").lower())
    unique = pd.Series(hosts.unique())
    parts = unique.map(extract)
    domain = dict(
        zip(unique, parts.map(lambda p: p.top_domain_under_public_suffix or p.fqdn), strict=True)
    )
    suffix = dict(zip(unique, parts.map(lambda p: p.suffix), strict=True))
    documents["domain"] = hosts.map(domain)
    documents["suffix"] = hosts.map(suffix)


SCAN_PATTERNS = {
    "BlankLine": "\n\n",
    "Tab": "\t",
    "CarriageReturn": "\r",
    "OpenBrace": "{",
    "CloseBrace": "}",
    "EndOfText": "<|endoftext|>",
}


def scan_text(raw_dir: Path, cache: Path) -> dict[str, int]:
    """Number of documents whose raw text contains each pattern (cached: reads all text)."""
    if cache.exists():
        return json.loads(cache.read_text())
    counts = dict.fromkeys(SCAN_PATTERNS, 0)
    for source in sorted(raw_dir.glob("*.parquet")):
        parquet = pq.ParquetFile(source)
        for group in range(parquet.metadata.num_row_groups):
            text = parquet.read_row_group(group, columns=["text"]).column("text")
            for name, pattern in SCAN_PATTERNS.items():
                counts[name] += pc.sum(pc.match_substring(text, pattern)).as_py() or 0
    cache.write_text(json.dumps(counts))
    return counts


def example_rows(documents: pd.DataFrame, raw_dir: Path, seed: int = 0) -> list[list[str]]:
    """The opening of one randomly chosen document at each integer quality score."""
    sources = sorted(raw_dir.glob("*.parquet"))
    file_rows = [pq.ParquetFile(source).metadata.num_rows for source in sources]
    starts = np.concatenate([[0], np.cumsum(file_rows)])
    rng = np.random.default_rng(seed)
    rows = []
    for score in sorted(documents["int_score"].unique()):
        candidates = np.flatnonzero((documents["int_score"] == score).to_numpy())
        for index in rng.permutation(candidates)[:200]:
            file = int(np.searchsorted(starts, index, side="right")) - 1
            parquet, row = pq.ParquetFile(sources[file]), int(index - starts[file])
            for group in range(parquet.metadata.num_row_groups):
                group_rows = parquet.metadata.row_group(group).num_rows
                if row < group_rows:
                    break
                row -= group_rows
            text = parquet.read_row_group(group, columns=["text"]).column("text")[row].as_py()
            excerpt = " ".join(text[:420].split()).rsplit(" ", 1)[0]
            if excerpt.isascii():  # keeps the excerpt safe to typeset
                rows.append(
                    [
                        f"{documents['score'].iloc[index]:.2f}",
                        tex(documents["domain"].iloc[index]),
                        tex(excerpt) + r"\ldots",
                    ]
                )
                break
    return rows


def suffix_group(suffix: str) -> str:
    last = suffix.split(".")[-1]
    if last in {"com", "org", "edu", "gov", "net"}:
        return "." + last
    if suffix.startswith(("ac.", "edu.")):
        return "academic, non-US (.ac.*, .edu.*)"
    if suffix.startswith(("gov.", "gc.")):
        return "government, non-US (.gov.*, .gc.*)"
    return "other"


def tex(text: str) -> str:
    for char, replacement in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        text = text.replace(char, replacement)
    return text


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def write_table(path: Path, rows: list[list[str]]) -> None:
    path.write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


def figure_lengths(documents: pd.DataFrame, path: Path) -> None:
    n = documents["n_tokens"].to_numpy()
    bins = np.logspace(np.log10(max(n.min(), 1)), np.log10(n.max() + 1), 70)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), sharex=True)
    for ax, weights, title in [
        (axes[0], np.full(len(n), 1 / len(n)), "Share of documents"),
        (axes[1], n / n.sum(), "Share of tokens"),
    ]:
        ax.hist(n, bins=bins, weights=100 * weights, color=BLUE, linewidth=0)
        ax.axvline(CONTEXT_LENGTH, color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_title(title + " (% per bin)")
        ax.set_xlabel("Tokens per document")
        ax.grid(axis="x", visible=False)
    axes[0].annotate(
        "context length\n2,048",
        xy=(CONTEXT_LENGTH, axes[0].get_ylim()[1] * 0.92),
        xytext=(6, 0),
        textcoords="offset points",
        va="top",
        fontsize=8,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_years(by_year: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    ax.bar(by_year.index.astype(str), 100 * by_year["token_share"], color=BLUE, width=0.7)
    ax.set_title("Share of tokens by crawl year (%)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_coverage(vocab: np.ndarray, path: Path) -> None:
    coverage = np.cumsum(np.sort(vocab)[::-1]) / vocab.sum()
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.plot(np.arange(1, VOCAB_SIZE + 1), 100 * coverage, color=BLUE, linewidth=1.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 102)
    ax.set_title("Cumulative share of all tokens (%)")
    ax.set_xlabel("Vocabulary entries, most frequent first")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    root = Path(os.environ["LLMPT_ROOT"])
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=root / "data/raw/fineweb-edu/sample/10BT")
    parser.add_argument("--tokens-dir", type=Path, default=root / "data/tokens/fineweb-edu-10bt")
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()
    tables, figures = args.paper_dir / "tables", args.paper_dir / "figures"

    manifest = json.loads((args.tokens_dir / "manifest.json").read_text())
    assert manifest["complete"], "tokenization was a partial test run"
    documents, vocab = load(args.raw_dir, args.tokens_dir)
    add_site_columns(documents)
    n = documents["n_tokens"]
    total_docs, total_tokens = len(documents), int(n.sum())
    numbers: dict[str, str] = {}
    stats: dict[str, object] = {}

    # --- Overview and tokenizer -------------------------------------------------
    gpt2_tokens = int(documents["token_count"].sum())
    numbers["Docs"] = f"{total_docs:,}"
    numbers["Tokens"] = f"{total_tokens:,}"
    numbers["TokensB"] = f"{total_tokens / 1e9:.2f}"
    numbers["GptTokens"] = f"{gpt2_tokens:,}"
    numbers["GptTokensB"] = f"{gpt2_tokens / 1e9:.2f}"
    numbers["TokenRatio"] = f"{total_tokens / gpt2_tokens:.3f}"
    numbers["TokenExcessPct"] = pct(total_tokens / gpt2_tokens - 1)
    numbers["CharsPerToken"] = f"{documents['n_chars'].sum() / total_tokens:.2f}"
    numbers["BytesPerToken"] = f"{documents['n_bytes'].sum() / total_tokens:.2f}"
    numbers["TextGB"] = f"{documents['n_bytes'].sum() / 1e9:.1f}"
    numbers["TokenGB"] = f"{2 * total_tokens / 1e9:.1f}"

    used = int((vocab > 0).sum())
    probabilities = vocab[vocab > 0] / total_tokens
    order = np.argsort(vocab)[::-1]
    coverage = np.cumsum(vocab[order]) / total_tokens
    numbers["VocabUsed"] = f"{used:,}"
    numbers["VocabUnused"] = f"{VOCAB_SIZE - used:,}"
    numbers["VocabRare"] = f"{int(((vocab > 0) & (vocab < 100)).sum()):,}"
    numbers["UnigramEntropyBits"] = f"{-(probabilities * np.log2(probabilities)).sum():.2f}"
    numbers["UnigramEntropyNats"] = f"{-(probabilities * np.log(probabilities)).sum():.2f}"
    numbers["UniformNats"] = f"{np.log(VOCAB_SIZE):.2f}"
    for k, name in [(100, "Hundred"), (1000, "Thousand"), (10000, "TenThousand")]:
        numbers[f"CoverTop{name}"] = pct(coverage[k - 1])
    numbers["TokensForHalf"] = f"{int(np.searchsorted(coverage, 0.5)) + 1:,}"
    numbers["TokensForNinetyNine"] = f"{int(np.searchsorted(coverage, 0.99)) + 1:,}"
    tokenizer = load_tokenizer()
    top_tokens = [(tokenizer.convert_ids_to_tokens(int(i)), int(vocab[i])) for i in order[:20]]
    unused_ids = np.flatnonzero(vocab == 0)
    stats["top_tokens"] = top_tokens
    stats["unused_examples"] = tokenizer.convert_ids_to_tokens(unused_ids[:60].tolist())
    stats["unused_special"] = [
        t for t in tokenizer.all_special_tokens if vocab[tokenizer.convert_tokens_to_ids(t)] == 0
    ]
    pieces = tokenizer.convert_ids_to_tokens(list(range(VOCAB_SIZE)))
    special_ids = set(tokenizer.all_special_ids)
    scan = scan_text(args.raw_dir, args.tokens_dir / "text_scan.json")
    for name, count in scan.items():
        numbers[f"DocsWith{name}"] = f"{count:,}"
        numbers[f"DocsWith{name}Pct"] = pct(count / total_docs, 2)
    numbers["NewlineTokens"] = f"{int(vocab[tokenizer.convert_tokens_to_ids('Ċ')]):,}"
    special_counts = {pieces[i]: int(vocab[i]) for i in sorted(special_ids)}
    stats["special_token_counts"] = special_counts
    numbers["SpecialTokens"] = f"{len(special_ids)}"
    numbers["SpecialInText"] = f"{sum(special_counts.values()):,}"
    numbers["EndOfTextInText"] = f"{special_counts['<|endoftext|>']:,}"
    figure_coverage(vocab, figures / "data_vocab_coverage.pdf")

    # --- Document lengths -------------------------------------------------------
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    values = n.quantile(quantiles)
    write_table(
        tables / "data_length_quantiles_head.tex",
        [[f"{int(100 * q)}\\%" for q in quantiles] + ["Max", "Mean"]],
    )
    write_table(
        tables / "data_length_quantiles_body.tex",
        [[f"{int(v):,}" for v in values] + [f"{int(n.max()):,}", f"{n.mean():,.0f}"]],
    )
    long_docs = n > CONTEXT_LENGTH
    numbers["MedianLength"] = f"{int(n.median()):,}"
    numbers["MeanLength"] = f"{n.mean():,.0f}"
    numbers["MaxLength"] = f"{int(n.max()):,}"
    numbers["FitPct"] = pct(1 - long_docs.mean())
    numbers["LongDocPct"] = pct(long_docs.mean())
    numbers["LongTokenPct"] = pct(n[long_docs].sum() / total_tokens)
    # Tokens that lie beyond the first context window of their document.
    numbers["BeyondFirstWindowPct"] = pct((n - CONTEXT_LENGTH).clip(lower=0).sum() / total_tokens)
    numbers["ShortDocs"] = f"{int((n < 50).sum()):,}"
    numbers["ShortDocPct"] = pct((n < 50).mean(), 2)
    numbers["MinLength"] = f"{int(n.min()):,}"
    numbers["WindowsM"] = f"{total_tokens / CONTEXT_LENGTH / 1e6:.2f}"
    numbers["DocsPerWindow"] = f"{CONTEXT_LENGTH / (n.mean() + 1):.1f}"
    figure_lengths(documents, figures / "data_lengths.pdf")

    # --- Source composition -----------------------------------------------------
    documents["year"] = documents["dump"].str.extract(r"CC-MAIN-(\d{4})")[0].astype(int)
    by_year = documents.groupby("year")["n_tokens"].agg(["size", "sum"])
    by_year = by_year.reindex(range(by_year.index.min(), by_year.index.max() + 1), fill_value=0)
    by_year["token_share"] = by_year["sum"] / total_tokens
    figure_years(by_year, figures / "data_crawl_years.pdf")
    numbers["Dumps"] = f"{documents['dump'].nunique()}"
    numbers["FirstYear"], numbers["LastYear"] = str(by_year.index.min()), str(by_year.index.max())
    numbers["TopYear"] = str(by_year["token_share"].idxmax())
    numbers["MissingYears"] = ", ".join(str(y) for y in by_year.index[by_year["size"] == 0])
    numbers["TopYearPct"] = pct(by_year["token_share"].max())
    stats["by_year"] = {int(y): float(s) for y, s in by_year["token_share"].items()}

    by_domain = documents.groupby("domain")["n_tokens"].agg(["size", "sum"])
    by_domain = by_domain.sort_values("sum", ascending=False)
    domain_coverage = by_domain["sum"].cumsum() / total_tokens
    numbers["Domains"] = f"{len(by_domain):,}"
    numbers["SingletonDomainPct"] = pct((by_domain["size"] == 1).mean())
    for k, name in [(10, "Ten"), (100, "Hundred"), (1000, "Thousand"), (10000, "TenThousand")]:
        numbers[f"DomainTop{name}Pct"] = pct(domain_coverage.iloc[k - 1])
    numbers["DomainsForHalf"] = f"{int(np.searchsorted(domain_coverage.to_numpy(), 0.5)) + 1:,}"
    write_table(
        tables / "data_top_domains.tex",
        [
            [
                tex(domain),
                f"{int(row['size']):,}",
                pct(row["size"] / total_docs, 2),
                pct(row["sum"] / total_tokens, 2),
            ]
            for domain, row in by_domain.head(15).iterrows()
        ],
    )
    stats["top_domains"] = {
        d: float(r["sum"] / total_tokens) for d, r in by_domain.head(40).iterrows()
    }

    documents["site_type"] = documents["suffix"].map(suffix_group)
    by_type = documents.groupby("site_type")["n_tokens"].agg(["size", "sum"])
    by_type = by_type.sort_values("sum", ascending=False)
    write_table(
        tables / "data_site_types.tex",
        [
            [tex(kind), pct(row["size"] / total_docs), pct(row["sum"] / total_tokens)]
            for kind, row in by_type.iterrows()
        ],
    )
    stats["site_types"] = {k: float(r["sum"] / total_tokens) for k, r in by_type.iterrows()}

    by_score = documents.groupby("int_score")["n_tokens"].agg(["size", "sum", "median"])
    write_table(
        tables / "data_scores.tex",
        [
            [
                str(score),
                f"{int(row['size']):,}",
                pct(row["size"] / total_docs, 2),
                pct(row["sum"] / total_tokens, 2),
                f"{int(row['median']):,}",
            ]
            for score, row in by_score.iterrows()
        ],
    )
    write_table(tables / "data_examples.tex", example_rows(documents, args.raw_dir))
    numbers["ScoreMin"] = f"{documents['score'].min():.2f}"
    numbers["ScoreMedian"] = f"{documents['score'].median():.2f}"
    numbers["ScoreMax"] = f"{documents['score'].max():.2f}"

    # --- Quality checks ---------------------------------------------------------
    hash_counts = documents["text_hash"].value_counts()
    duplicated = hash_counts[hash_counts > 1]
    is_extra = documents["text_hash"].duplicated(keep="first")
    numbers["DupGroups"] = f"{len(duplicated):,}"
    numbers["DupExtraDocs"] = f"{int(is_extra.sum()):,}"
    numbers["DupExtraDocPct"] = pct(is_extra.mean(), 2)
    numbers["DupExtraTokenPct"] = pct(n[is_extra].sum() / total_tokens, 2)
    numbers["DupLargestGroup"] = f"{int(hash_counts.iloc[0]):,}"
    url_extra = documents["url"].duplicated(keep="first")
    numbers["DupUrlDocs"] = f"{int(url_extra.sum()):,}"
    numbers["DupUrlDocPct"] = pct(url_extra.mean(), 2)
    numbers["DupUrlSameTextPct"] = pct((url_extra & is_extra).sum() / max(url_extra.sum(), 1))
    numbers["LangMin"] = f"{documents['language_score'].min():.2f}"
    numbers["LangMedian"] = f"{documents['language_score'].median():.2f}"
    numbers["LangLowPct"] = pct((documents["language_score"] < 0.8).mean(), 2)
    # Each k-byte UTF-8 character contributes (k - 1) extra bytes to (n_bytes - n_chars).
    # Dividing by n_chars gives (b + 2c + 3d) / n_chars >= (b + c + d) / n_chars, an upper
    # bound on the non-ASCII character share; dividing by n_bytes gives the extra-byte share.
    non_ascii_upper = (
        (documents["n_bytes"] - documents["n_chars"]) / documents["n_chars"].clip(lower=1)
    ).clip(upper=1.0)
    numbers["NonAsciiDocPct"] = pct((non_ascii_upper > 0.1).mean(), 2)
    numbers["NonAsciiBytePct"] = pct(
        (documents["n_bytes"] - documents["n_chars"]).sum() / documents["n_bytes"].sum(), 2
    )
    stats["duplicate_group_sizes"] = hash_counts.head(10).tolist()
    stats["by_score"] = {int(s): r.to_dict() for s, r in by_score.iterrows()}

    macros = "".join(
        f"\\newcommand{{\\data{name}}}{{{value}}}\n" for name, value in numbers.items()
    )
    (tables / "data_numbers.tex").write_text(
        "% Generated by scripts/analyze_data.py; do not edit.\n" + macros
    )
    stats["numbers"] = numbers
    (args.tokens_dir / "analysis.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
