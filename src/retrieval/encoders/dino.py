from dataclasses import dataclass, field
from typing import Literal

from retrieval.encoders.transforms import TransformSpec


@dataclass(frozen=True)
class EncoderConfig:
    """Which backbone output to take, and how to load and preprocess it.

    `source` picks the tensor taken from the model:
    - "final_norm": `last_hidden_state` (after the final norm); `layer` must be None.
    - "hidden_state": `hidden_states[layer]` (before the final norm;
      `layer=0` is the embedding output); `layer` must be an int >= 0.
    """

    source: Literal["final_norm", "hidden_state"]
    layer: int | None
    model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    device: str = "cpu"
    transform_spec: TransformSpec = field(default_factory=TransformSpec)

    def __post_init__(self) -> None:
        if self.source == "final_norm":
            if self.layer is not None:
                raise ValueError(
                    f"source 'final_norm' needs layer=None, got layer={self.layer}"
                )
        elif self.source == "hidden_state":
            if self.layer is None or self.layer < 0:
                raise ValueError(
                    f"source 'hidden_state' needs an int layer >= 0, "
                    f"got layer={self.layer}"
                )
        else:
            raise ValueError(
                f"source must be 'final_norm' or 'hidden_state', got {self.source!r}"
            )
