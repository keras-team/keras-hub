import keras
from keras import layers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.text_to_image_preprocessor import (
    TextToImagePreprocessor,
)


@keras_hub_export("keras_hub.models.FluxTextToImagePreprocessor")
class FluxTextToImagePreprocessor(TextToImagePreprocessor):
    """FLUX.1 text-to-image model preprocessor.

    Tokenizes each prompt twice, as diffusers' `FluxPipeline` does:

    - for the CLIP-L text encoder, lower-cased, with start and end tokens,
      and padded (with the end token) or truncated to 77 tokens;
    - for the T5-XXL text encoder, with an end token, and padded or
      truncated to the T5 `sequence_length` (`256` for FLUX.1 [schnell] and
      `512` for FLUX.1 [dev]).

    This layer is meant for use with `keras_hub.models.FluxTextToImage`.

    For use with generation, the layer exposes one method,
    `generate_preprocess()`, which is also what calling the layer does.

    Args:
        clip_l_preprocessor: A `keras_hub.models.CLIPPreprocessor` instance.
        t5_preprocessor: A `keras_hub.models.T5Preprocessor` instance.

    Call arguments:
        x: A string, a list of strings, or a string tensor of prompts.

    Returns:
        A dict with `"clip_l"` and `"t5"` int tensors of token ids, of shapes
        `(batch_size, 77)` and `(batch_size, t5_sequence_length)`.

    Example:
    ```python
    preprocessor = keras_hub.models.FluxTextToImagePreprocessor.from_preset(
        "hf://black-forest-labs/FLUX.1-schnell"
    )
    preprocessor("A cat holding a sign that says hello world")
    preprocessor(["a red bicycle", "a blue house"])
    ```
    """

    backbone_cls = FluxBackbone

    def __init__(
        self,
        clip_l_preprocessor,
        t5_preprocessor,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.clip_l_preprocessor = clip_l_preprocessor
        self.t5_preprocessor = t5_preprocessor

    @property
    def sequence_length(self):
        """The padded length of the T5 token sequence.

        The CLIP-L sequence length is fixed by its position embeddings (77).
        """
        return self.t5_preprocessor.sequence_length

    @sequence_length.setter
    def sequence_length(self, value):
        self.t5_preprocessor.sequence_length = value

    def build(self, input_shape):
        self.built = True

    def generate_preprocess(self, x):
        """Convert prompts to CLIP-L and T5 token ids."""
        return {
            "clip_l": self.clip_l_preprocessor({"prompts": x, "images": None})[
                "token_ids"
            ],
            "t5": self.t5_preprocessor(x)["token_ids"],
        }

    def call(self, x):
        return self.generate_preprocess(x)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "clip_l_preprocessor": layers.serialize(
                    self.clip_l_preprocessor
                ),
                "t5_preprocessor": layers.serialize(self.t5_preprocessor),
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        for layer_name in ("clip_l_preprocessor", "t5_preprocessor"):
            if isinstance(config.get(layer_name), dict):
                config[layer_name] = keras.layers.deserialize(
                    config[layer_name]
                )
        return cls(**config)
