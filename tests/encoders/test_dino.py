import dataclasses

import pytest

from retrieval.encoders.dino import EncoderConfig
from retrieval.encoders.transforms import TransformSpec


@pytest.mark.parametrize(
    "source, layer",
    [
        pytest.param("final_norm", None, id="final_norm"),
        pytest.param("hidden_state", 0, id="embedding_output"),
        pytest.param("hidden_state", 12, id="last_block_pre_norm"),
    ],
)
def test_config_accepts(source: str, layer: int | None) -> None:
    config = EncoderConfig(source=source, layer=layer)  # type: ignore[arg-type]
    assert (config.source, config.layer) == (source, layer)


def test_config_defaults() -> None:
    config = EncoderConfig(source="final_norm", layer=None)
    assert config.model_id == "facebook/dinov3-vits16-pretrain-lvd1689m"
    assert config.device == "cpu"
    assert config.transform_spec == TransformSpec()


def test_config_is_frozen() -> None:
    config = EncoderConfig(source="final_norm", layer=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.device = "cuda"  # type: ignore[misc]


@pytest.mark.parametrize(
    "source, layer, match",
    [
        pytest.param(
            "final_norm",
            3,
            r"source 'final_norm' needs layer=None, got layer=3",
            id="norm_with_layer",
        ),
        pytest.param(
            "hidden_state",
            None,
            r"source 'hidden_state' needs an int layer >= 0, got layer=None",
            id="state_no_layer",
        ),
        pytest.param(
            "hidden_state",
            -1,
            r"source 'hidden_state' needs an int layer >= 0, got layer=-1",
            id="negative_layer",
        ),
        pytest.param(
            "pre_norm",
            None,
            r"source must be 'final_norm' or 'hidden_state', got 'pre_norm'",
            id="unknown_source",
        ),
    ],
)
def test_config_rejects(source: str, layer: int | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EncoderConfig(source=source, layer=layer)  # type: ignore[arg-type]
