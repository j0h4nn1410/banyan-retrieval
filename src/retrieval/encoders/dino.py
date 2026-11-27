from dataclasses import dataclass, field
from typing import Literal

import torch
from transformers import AutoConfig, AutoModel

from retrieval.encoders.base import EncoderOutput, grid_size, split_tokens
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


def check_pixels(pixels: torch.Tensor, patch_size: int) -> int:
    """Validate pixels (N, 3, H, W) float32 with H == W; return G = H // patch_size."""

    if pixels.ndim != 4:
        raise ValueError(
            f"pixels must have 4 dimensions (N, 3, H, W), got {pixels.ndim}"
        )

    if pixels.dtype != torch.float32:
        raise ValueError(f"pixels must be float32, got {pixels.dtype}")

    _, channels, height, width = pixels.shape
    if channels != 3:
        raise ValueError(f"pixels must have 3 channels, got {channels}")

    if height != width:
        raise ValueError(f"pixels must be square, got H={height}, W={width}")

    # grid_size rejects a size that is not a multiple; `//` alone would floor it.
    return grid_size(height, patch_size)


class DinoEncoder:
    """Frozen DINO ViT from Hugging Face; implements the `Encoder` protocol."""

    def __init__(self, config: EncoderConfig) -> None:
        # The model config is a small file: check against it before loading weights.
        hf_config = AutoConfig.from_pretrained(config.model_id)
        num_layers: int = hf_config.num_hidden_layers
        if config.layer is not None and config.layer > num_layers:
            raise ValueError(
                f"layer must be <= {num_layers} for {config.model_id}, "
                f"got layer={config.layer}"
            )
        grid_size(config.transform_spec.size, hf_config.patch_size)

        self._config = config
        self._patch_size: int = hf_config.patch_size
        # Plain Dinov2Config has no such field, hence the default.
        self._num_registers: int = getattr(hf_config, "num_register_tokens", 0)

        model = AutoModel.from_pretrained(config.model_id, dtype=torch.float32)
        self._model = model.to(config.device).eval()

    @property
    def model_id(self) -> str:
        return self._config.model_id

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def num_registers(self) -> int:
        return self._num_registers

    @property
    def transform_spec(self) -> TransformSpec:
        return self._config.transform_spec

    def encode(self, pixels: torch.Tensor) -> EncoderOutput:
        """pixels (N, 3, H, W) float32 -> cls (N, U), patches (N, G, G, U).

        One forward pass. The outputs stay on `config.device`.
        """
        grid = check_pixels(pixels, self._patch_size)
        use_hidden_state = self._config.source == "hidden_state"

        with torch.inference_mode():
            output = self._model(
                pixel_values=pixels.to(self._config.device),
                output_hidden_states=use_hidden_state,
            )
            if use_hidden_state:
                hidden = output.hidden_states[self._config.layer]
            else:
                hidden = output.last_hidden_state

            return split_tokens(hidden, self._num_registers, grid)
