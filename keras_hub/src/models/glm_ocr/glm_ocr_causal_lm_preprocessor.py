import re

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.models.glm_ocr.glm_ocr_image_converter import (
    GlmOcrImageConverter,
)
from keras_hub.src.models.glm_ocr.glm_ocr_tokenizer import GlmOcrTokenizer
from keras_hub.src.models.qwen3_vl.qwen3_vl_causal_lm_preprocessor import (
    Qwen3VLCausalLMPreprocessor,
)
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import in_tf_function
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.GlmOcrCausalLMPreprocessor")
class GlmOcrCausalLMPreprocessor(Qwen3VLCausalLMPreprocessor):
    """GLM-OCR Causal LM preprocessor for text and images.

    Provide a rendered prompt with one `<|image|>` marker per image, in the
    order the images are supplied. Separate each image marker from the next
    with text, for example by wrapping each in `<|begin_of_image|>` and
    `<|end_of_image|>`. KerasHub does not apply a chat template.

    Args:
        tokenizer: A `keras_hub.models.GlmOcrTokenizer` instance.
        image_converter: A `keras_hub.layers.GlmOcrImageConverter` instance.
            Defaults to `None`. Required to pass images.
        sequence_length: int. Length of the packed inputs. Defaults to
            `1024`.
        add_start_token: bool. Whether to prepend a tokenizer start token
            if available. Defaults to `False`.
        add_end_token: bool. Whether to append the tokenizer end token for
            training. Defaults to `True`.

    Call arguments:
        x: A string, a list of strings, or a dict with `"prompts"` and
            optional `"images"`. For a single prompt, pass an image or a
            list of images of shape `(height, width, 3)`. For a list of
            prompts, pass one such entry per prompt, using `None` for a
            prompt without images. Video keys and video markers raise
            `ValueError` in eager calls. A video marker in a TensorFlow
            graph raises `tf.errors.InvalidArgumentError` at runtime.
        y: Label data. Should be `None`, as the layer generates labels.
        sample_weight: Label weights. Should be `None`.
        sequence_length: Pass to override the configured sequence length.

    Returns:
        A tuple of model inputs, next-token labels and sample weights.
        The model inputs contain `"token_ids"`, `"padding_mask"` and
        `"position_ids"`. With an image converter, they also contain
        `"pixel_values"`, `"image_grid_thw"` and `"vision_indices"`.
        Image placeholder labels receive zero weight.
        `generate_preprocess()` returns the model inputs alone.

    Examples:
    ```python
    # Given a GLM-OCR tokenizer and an RGB image.
    preprocessor = keras_hub.models.GlmOcrCausalLMPreprocessor(
        tokenizer, image_converter=keras_hub.layers.GlmOcrImageConverter()
    )
    prompt = (
        "[gMASK]<sop><|user|>\\n"
        "<|begin_of_image|><|image|><|end_of_image|>\\n"
        "Text Recognition:<|assistant|>\\n"
    )
    inputs = preprocessor.generate_preprocess(
        {"prompts": prompt, "images": image}
    )
    ```
    """

    backbone_cls = GlmOcrBackbone
    tokenizer_cls = GlmOcrTokenizer
    image_converter_cls = GlmOcrImageConverter
    video_converter_cls = None

    _INPUT_KEYS = ("prompts", "images")

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=1024,
        add_start_token=False,
        add_end_token=True,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            image_converter=image_converter,
            video_converter=None,
            sequence_length=sequence_length,
            add_start_token=add_start_token,
            add_end_token=add_end_token,
            **kwargs,
        )

    def _check_inputs(self, x):
        super()._check_inputs(x)
        prompts = x["prompts"] if isinstance(x, dict) else x
        marker = self.tokenizer.video_token
        message = f"GLM-OCR does not support the `{marker}` video marker."
        if in_tf_function():
            matches = tf.strings.regex_full_match(
                prompts, rf"(?s).*{re.escape(marker)}.*"
            )
            tf.debugging.assert_equal(
                tf.reduce_any(matches), False, message=message
            )
        else:
            prompts, _, _ = canonicalize_python_string_inputs(prompts)
            if any(marker in prompt for prompt in prompts):
                raise ValueError(message)

    def get_config(self):
        config = super().get_config()
        config.pop("default_video_fps")
        return config
