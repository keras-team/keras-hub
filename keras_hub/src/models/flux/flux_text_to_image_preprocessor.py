import keras
from keras import layers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.clip.clip_preprocessor import CLIPPreprocessor
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.models.flux.flux_backbone import FluxBackbone
from keras_hub.src.models.t5.t5_preprocessor import T5Preprocessor
from keras_hub.src.models.t5.t5_tokenizer import T5Tokenizer
from keras_hub.src.models.text_to_image_preprocessor import (
    TextToImagePreprocessor,
)


@keras_hub_export("keras_hub.models.FluxTextToImagePreprocessor")
class FluxTextToImagePreprocessor(TextToImagePreprocessor):
    """FLUX.1 text-to-image model preprocessor.

    This preprocessing layer is meant for use with
    `keras_hub.models.FluxTextToImage`. It tokenizes the prompts twice: for
    the CLIP-L text encoder, padded to 77 tokens with the end-of-text token,
    and for the T5-XXL text encoder, padded to 512 tokens with the padding
    token, as `FluxPipeline` does.

    For use with generation, the layer exposes one method,
    `generate_preprocess()`.

    Args:
        clip_l_preprocessor: A `keras_hub.models.CLIPPreprocessor` instance.
        t5_preprocessor: A `keras_hub.models.T5Preprocessor` instance.
            `keras_hub.models.FluxTextToImage` requires it.

    Examples:
    ```python
    preprocessor = keras_hub.models.FluxTextToImagePreprocessor.from_preset(
        "hf://black-forest-labs/FLUX.1-schnell"
    )
    token_ids = preprocessor.generate_preprocess(["a cat", "a dog"])
    token_ids["clip_l"]  # (2, 77)
    token_ids["t5"]  # (2, 512)
    ```
    """

    backbone_cls = FluxBackbone

    def __init__(
        self,
        clip_l_preprocessor,
        t5_preprocessor=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.clip_l_preprocessor = clip_l_preprocessor
        self.t5_preprocessor = t5_preprocessor

    @property
    def sequence_length(self):
        """The padded length of the CLIP-L input sequences."""
        return self.clip_l_preprocessor.sequence_length

    def build(self, input_shape):
        self.built = True

    def generate_preprocess(self, x):
        """Tokenize prompts for both text encoders.

        Args:
            x: A string, a list of strings, or a string tensor.

        Returns:
            A dict with `"clip_l"` and `"t5"` token ids.
        """
        if self.t5_preprocessor is None:
            raise ValueError(
                "FLUX.1 conditions on T5 embeddings, so "
                "`FluxTextToImagePreprocessor` needs a `t5_preprocessor`. "
                "Received: t5_preprocessor=None"
            )
        token_ids = {}
        token_ids["clip_l"] = self.clip_l_preprocessor(
            {"prompts": x, "images": None}
        )["token_ids"]
        token_ids["t5"] = self.t5_preprocessor(x)["token_ids"]
        return token_ids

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
        for layer_name in (
            "clip_l_preprocessor",
            "t5_preprocessor",
        ):
            if layer_name in config and isinstance(config[layer_name], dict):
                config[layer_name] = keras.layers.deserialize(
                    config[layer_name]
                )
        return cls(**config)

    @classmethod
    def _add_missing_kwargs(cls, loader, kwargs):
        """Build both preprocessors from a preset without a preprocessor.

        A diffusers repo has a CLIP tokenizer (`tokenizer/`) and a T5
        tokenizer (`tokenizer_2/`), which `loader.load_tokenizer` loads by
        class. They are padded as in `FluxPipeline`: 77 tokens for CLIP-L,
        512 for T5.
        """
        if "clip_l_preprocessor" not in kwargs:
            tokenizer = loader.load_tokenizer(
                CLIPTokenizer, config_file="clip_l_tokenizer.json"
            )
            kwargs["clip_l_preprocessor"] = CLIPPreprocessor(
                tokenizer,
                sequence_length=77,
                # `CLIPTokenizer` already lowercases the prompts.
                to_lower=False,
                config_file="clip_l_preprocessor.json",
                name="clip_l_preprocessor",
            )
        if "t5_preprocessor" not in kwargs:
            tokenizer = loader.load_tokenizer(
                T5Tokenizer, config_file="t5_tokenizer.json"
            )
            kwargs["t5_preprocessor"] = T5Preprocessor(
                tokenizer,
                sequence_length=512,
                config_file="t5_preprocessor.json",
                name="t5_preprocessor",
            )
        return kwargs
