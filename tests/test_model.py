import pytest

from llm_pretraining.model import build_model

EXPECTED_PARAMETERS = {"tiny": 15_796_480, "300m": 307_274_752, "1b": 981_566_976}


@pytest.mark.parametrize("size", EXPECTED_PARAMETERS)
def test_parameter_count(size):
    model = build_model(size)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS[size]
