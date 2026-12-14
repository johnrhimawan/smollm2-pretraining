"""Two evaluations written out by hand: perplexity on WikiText-103 and BLiMP.

    python -m llm_pretraining.evaluate MODEL OUTPUT.json [--limit N]

MODEL is a Hugging Face model folder or name, so the same code scores our model
and reference models. Both evaluations use only the model's probabilities for
text: nothing is generated.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import get_dataset_config_names, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

WINDOW = 1024  # GPT-2's context, the shortest among the models we compare
STRIDE = 512


def start_token(tokenizer) -> int:
    """The token a document starts with: end-of-text for all the models we compare."""
    for token in (tokenizer.bos_token_id, tokenizer.eos_token_id):
        if token is not None:
            return token
    raise ValueError("tokenizer has neither a beginning nor an end token")


@torch.no_grad()
def stream_loss(model, ids: torch.Tensor, device) -> tuple[float, int]:
    """Total next-token loss in nats over a long token stream, and the tokens scored.

    The stream is read in overlapping windows. In each window after the first,
    only the last STRIDE tokens are scored, so every scored token has at least
    WINDOW - STRIDE tokens of context. ``ids[0]`` is given and not scored.
    """
    total, scored, done = 0.0, 0, 1  # done = position of the first token not yet scored
    while done < len(ids):
        end = min(done + STRIDE, len(ids)) if done > 1 else min(WINDOW, len(ids))
        begin = max(0, end - WINDOW)
        window = ids[begin:end].unsqueeze(0).to(device)
        logits = model(window).logits[0, :-1].float()
        losses = F.cross_entropy(logits, window[0, 1:], reduction="none")
        fresh = losses[done - begin - 1 :]  # losses[i] predicts ids[begin + i + 1]
        total += fresh.sum().item()
        scored += len(fresh)
        done = end
    return total, scored


def wikitext(model, tokenizer, device, limit: int | None) -> dict:
    rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]
    text = "".join(rows[:limit] if limit else rows)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    ids = torch.cat([torch.tensor([start_token(tokenizer)]), ids])
    total, scored = stream_loss(model, ids, device)
    n_bytes = len(text.encode())
    return {
        "tokens": scored,
        "bytes": n_bytes,
        "nats_per_token": total / scored,
        "perplexity": math.exp(total / scored),
        # Comparable between tokenizers: the cost of the same text in bits, per byte of it.
        "bits_per_byte": total / math.log(2) / n_bytes,
    }


@torch.no_grad()
def sentence_log_probs(model, tokenizer, sentences: list[str], device) -> list[float]:
    """log P(sentence | start token) for each sentence, summed over its tokens."""
    start = start_token(tokenizer)
    encoded = [[start, *tokenizer(s, add_special_tokens=False).input_ids] for s in sentences]
    length = max(len(e) for e in encoded)
    ids = torch.full((len(encoded), length), start)
    for row, e in enumerate(encoded):
        ids[row, : len(e)] = torch.tensor(e)
    ids = ids.to(device)
    # Padding sits to the right, where a causal model's earlier outputs cannot see it.
    log_probs = F.log_softmax(model(ids).logits[:, :-1].float(), dim=-1)
    token_scores = log_probs.gather(2, ids[:, 1:, None]).squeeze(2)
    lengths = torch.tensor([len(e) - 1 for e in encoded], device=device)
    real = torch.arange(length - 1, device=device)[None, :] < lengths[:, None]
    return (token_scores * real).sum(1).tolist()


def blimp(model, tokenizer, device, limit: int | None, batch_size: int = 250) -> dict:
    """Share of pairs in which the grammatical sentence is the more probable one."""
    results = {}
    for name in sorted(get_dataset_config_names("nyu-mll/blimp")):
        pairs = load_dataset("nyu-mll/blimp", name, split="train")
        good, bad = pairs["sentence_good"][:limit], pairs["sentence_bad"][:limit]
        correct = 0
        for i in range(0, len(good), batch_size):
            g = sentence_log_probs(model, tokenizer, good[i : i + batch_size], device)
            b = sentence_log_probs(model, tokenizer, bad[i : i + batch_size], device)
            correct += sum(x > y for x, y in zip(g, b, strict=True))
        results[name] = correct / len(good)
    return {"mean": sum(results.values()) / len(results), "by_phenomenon": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="score only the first N rows of each dataset")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    results = {
        "model": args.model,
        "wikitext103_test": wikitext(model, tokenizer, device, args.limit),
        "blimp": blimp(model, tokenizer, device, args.limit),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "blimp"}, indent=1))
    print("blimp mean", results["blimp"]["mean"])


if __name__ == "__main__":
    main()
