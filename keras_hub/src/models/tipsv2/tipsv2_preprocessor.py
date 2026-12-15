"""Preprocessor for TIPSv2 models."""

import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.preprocessor import Preprocessor
from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
from keras_hub.src.models.tipsv2.tipsv2_image_converter import (
    TIPSv2ImageConverter,
)
from keras_hub.src.models.tipsv2.tipsv2_tokenizer import TIPSv2Tokenizer
from keras_hub.src.utils.tensor_utils import (
    convert_preprocessing_outputs_python,
)
from keras_hub.src.utils.tensor_utils import preprocessing_function


@keras_hub_export("keras_hub.models.TIPSv2Preprocessor")
class TIPSv2Preprocessor(Preprocessor):
    """TIPSv2 preprocessing layer.

    This preprocessing layer provides functionality for preprocessing inputs
    for TIPSv2 models. It handles both image and text preprocessing.

    Text is tokenized and padded or truncated to `sequence_length` with pad
    id `0`. No start or end token is added, matching the TIPSv2 text
    encoder. Images are resized and rescaled by the image converter.

    Args:
        tokenizer: `TIPSv2Tokenizer`. The tokenizer for text inputs.
        image_converter: `TIPSv2ImageConverter`. The image converter for
            image inputs. Defaults to `None`.
        sequence_length: int. Maximum text sequence length. Defaults to
            `64`.

    Call arguments:
        x: dict. Input data with a `"prompts"` key, an `"images"` key, or
            both. Any other input raises a `ValueError`.
        y: optional label data.
        sample_weight: optional sample weights.
        sequence_length: optional override for max sequence length.

    Examples:
    ```python
    preprocessor = keras_hub.models.TIPSv2Preprocessor.from_preset(
        "tipsv2_b14"
    )
    preprocessor({
        "images": np.random.rand(1, 448, 448, 3).astype("float32"),
        "prompts": ["a photo of a cat"],
    })
    ```
    """

    backbone_cls = TIPSv2Backbone
    tokenizer_cls = TIPSv2Tokenizer
    image_converter_cls = TIPSv2ImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tokenizer = tokenizer
        self.image_converter = image_converter
        self.sequence_length = sequence_length
        self.packer = None

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.packer = StartEndPacker(
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.sequence_length,
            return_padding_mask=True,
        )
        self.built = True

    def _call_python(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        if not self.built:
            self.build(None)
        if not isinstance(x, dict) or not (
            set(x) and set(x) <= {"prompts", "images"}
        ):
            received = sorted(x) if isinstance(x, dict) else type(x).__name__
            raise ValueError(
                "`TIPSv2Preprocessor` expects a dict with a `prompts` key, "
                f"an `images` key, or both. Received: {received}"
            )
        sequence_length = sequence_length or self.sequence_length
        prompts = x.get("prompts")
        images = x.get("images")
        outputs = {}
        if prompts is not None:
            token_ids, padding_mask = self.packer(
                self.tokenizer(prompts),
                sequence_length=sequence_length,
            )
            outputs["token_ids"] = token_ids
            outputs["padding_mask"] = padding_mask
        if images is not None:
            if self.image_converter:
                images = self.image_converter(images)
            outputs["images"] = images
        return convert_preprocessing_outputs_python(
            keras.utils.pack_x_y_sample_weight(outputs, y, sample_weight)
        )

    @preprocessing_function
    def _call_tf(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        return self._call_python(
            x, y=y, sample_weight=sample_weight, sequence_length=sequence_length
        )

    def call(
        self,
        x,
        y=None,
        sample_weight=None,
        sequence_length=None,
    ):
        if self._use_tf_workflow():
            return self._call_tf(
                x,
                y=y,
                sample_weight=sample_weight,
                sequence_length=sequence_length,
            )
        return self._call_python(
            x,
            y=y,
            sample_weight=sample_weight,
            sequence_length=sequence_length,
        )

    def get_config(self):
        config = super().get_config()
        config.update({"sequence_length": self.sequence_length})
        return config
