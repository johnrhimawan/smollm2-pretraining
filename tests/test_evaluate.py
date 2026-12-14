"""The hand-written scoring functions, checked on a small random model."""

import pytest
import torch
import torch.nn.functional as F

from llm_pretraining.evaluate import WINDOW, sentence_log_probs, start_token, stream_loss
from llm_pretraining.hf import to_hf_model
from llm_pretraining.model import build_model


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return to_hf_model(build_model("tiny")).eval()


def test_short_stream_matches_direct_loss(model):
    ids = torch.randint(0, 1000, (300,))
    total, scored = stream_loss(model, ids, torch.device("cpu"))
    with torch.no_grad():
        direct = F.cross_entropy(model(ids[None]).logits[0, :-1], ids[1:], reduction="sum")
    assert scored == 299
    assert total == pytest.approx(direct.item(), rel=1e-5)


def test_long_stream_scores_every_token_once(model):
    ids = torch.randint(0, 1000, (WINDOW * 2 + 77,))
    total, scored = stream_loss(model, ids, torch.device("cpu"))
    assert scored == len(ids) - 1
    # The first window is scored whole, so its part of the total is the direct loss.
    with torch.no_grad():
        first = F.cross_entropy(
            model(ids[None, :WINDOW]).logits[0, :-1], ids[1:WINDOW], reduction="sum"
        )
    assert total > first.item()


class WordTokenizer:
    bos_token_id = None
    eos_token_id = 0

    def __call__(self, sentence, add_special_tokens=True):
        return type("Encoding", (), {"input_ids": [len(w) + 1 for w in sentence.split()]})()


def test_padding_does_not_change_a_sentence_score(model):
    tokenizer = WordTokenizer()
    assert start_token(tokenizer) == 0
    short, long = "a bb ccc", "a bb ccc dddd eeeee ffffff"
    device = torch.device("cpu")
    alone = sentence_log_probs(model, tokenizer, [short], device)[0]
    padded = sentence_log_probs(model, tokenizer, [short, long], device)[0]
    assert alone == pytest.approx(padded, rel=1e-5)
    ids = torch.tensor([[0, 2, 3, 4]])
    with torch.no_grad():
        direct = -F.cross_entropy(model(ids).logits[0, :-1], ids[0, 1:], reduction="sum")
    assert alone == pytest.approx(direct.item(), rel=1e-5)
