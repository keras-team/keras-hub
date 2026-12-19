import re
import string

import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.siglip.siglip_backbone import SigLIPBackbone
from keras_hub.src.models.siglip.siglip_image_converter import (
    SigLIPImageConverter,
)
from keras_hub.src.models.siglip.siglip_tokenizer import SigLIPTokenizer
from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import convert_preprocessing_numeric
from keras_hub.src.utils.tensor_utils import in_no_convert_scope
from keras_hub.src.utils.tensor_utils import is_string_dtype
from keras_hub.src.utils.tensor_utils import prepare_python_text_inputs
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import try_import_tensorflow

tf = try_import_tensorflow()

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_RE2_WHITESPACE_RE = re.compile(r"[ \t\n\f\r]+")
_TF_STRIP_CHARS = " \t\n\x0b\x0c\r"


@keras_hub_export("keras_hub.models.SigLIPPreprocessor")
class SigLIPPreprocessor(CausalLMPreprocessor):
    """SigLIP preprocessor.

    This preprocessing layer is meant for use with
    `keras_hub.models.SigLIPBackbone`. By default, it will take in batches of
    strings and images, and return token ids and resized images.

    Args:
        tokenizer: A `keras_hub.models.SigLIPTokenizer` instance.
        image_converter: A `keras_hub.models.SigLIPImageConverter` instance.
        sequence_length: The length of the packed inputs.
        add_start_token: If `True`, the preprocessor will prepend the tokenizer
            start token to each input sequence. Defaults to `False`.
        add_end_token: If `True`, the preprocessor will append the tokenizer
            end token to each input sequence. Defaults to `True`.
        canonicalize_text: If `True`, the input strings will be canonicalized
            (converted to lowercase, punctuation removed, and stripped).

    Call arguments:
        x: A dict with `"prompts"` and `"images"` keys, where `"prompts"` is
            `tf.Tensor` or list of python strings and `"images"` are the image
            tensors.
        y: Label data. Should always be `None` since SigLIP doesn't need the
            label to calculate the loss.
        sample_weight: Label weights.
        sequence_length: Pass to override the configured `sequence_length` of
            the layer.

    Examples:
    ```python
    # Load the preprocessor from a preset.
    preprocessor = keras_hub.models.SigLIPPreprocessor.from_preset(
        "siglip_base_patch16_224"
    )

    # Tokenize the sentence and preprocess the image.
    preprocessor(
        {
            "prompts": "The quick brown fox jumped.",
            "images": np.ones(shape=(123, 123, 3)),
        }
    )

    # Tokenize a batch of sentences and preprocess a batch of images.
    preprocessor(
        {
            "prompts": ["The quick brown fox jumped.", "The fox slept."],
            "images": np.ones(shape=(2, 123, 123, 3)),
        }
    )
    ```
    """

    backbone_cls = SigLIPBackbone
    tokenizer_cls = SigLIPTokenizer
    image_converter_cls = SigLIPImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=64,
        add_start_token=False,
        add_end_token=True,
        canonicalize_text=True,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            add_start_token=add_start_token,
            add_end_token=add_end_token,
            **kwargs,
        )
        self.image_converter = image_converter
        self.canonicalize_text = bool(canonicalize_text)

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.packer = StartEndPacker(
            end_value=self.tokenizer.end_token_id,
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.sequence_length,
            return_padding_mask=True,
        )
        self.built = True

    def _canonicalize_inputs_python(self, inputs):
        return ascii_lower_python_strings(
            inputs,
            transform=lambda s: _RE2_WHITESPACE_RE.sub(
                " ", s.translate(_PUNCTUATION_TABLE)
            ).strip(_TF_STRIP_CHARS),
        )

    def _canonicalize_inputs_tf(self, inputs):
        # Ref: https://github.com/google-research/big_vision/blob/main/big_vision/evaluators/proj/image_text/prompt_engineering.py
        inputs = tf.convert_to_tensor(inputs)
        # Do lower case.
        inputs = tf.strings.lower(inputs)
        # Remove punctuation.
        inputs = tf.strings.regex_replace(
            inputs,
            (
                r"!|\"|#|\$|%|&|\\|'|\(|\)|\*|\+|,|-|\.|/|:|;|<|=|>|\?|@|\[|\\|"
                r"\]|\^|_|`|{|\||}|~"
            ),
            "",
        )
        inputs = tf.strings.regex_replace(inputs, r"\s+", " ")
        inputs = tf.strings.strip(inputs)
        return inputs

    def canonicalize_inputs(self, inputs):
        if tf is not None:
            return self._canonicalize_inputs_tf(inputs)
        return self._canonicalize_inputs_python(inputs)

    def _tokenize_and_pack(
        self, prompts, images, y, sample_weight, sequence_length
    ):
        sequence_length = sequence_length or self.sequence_length
        prompts = self.tokenizer(prompts)
        if self.image_converter:
            images = self.image_converter(images)
        token_ids, padding_mask = self.packer(
            prompts,
            sequence_length=sequence_length,
            add_start_value=self.add_start_token,
            add_end_value=self.add_end_token,
        )
        # The last token does not have a next token, so we truncate it out.
        x = {
            "token_ids": token_ids,
            "padding_mask": padding_mask,
            "images": images,
        }
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def _call_python(self, x, y=None, sample_weight=None, sequence_length=None):
        is_custom = (
            type(self).canonicalize_inputs
            is not SigLIPPreprocessor.canonicalize_inputs
        )
        if (
            tf is not None
            and self.canonicalize_text
            and not in_no_convert_scope()
        ):
            if is_custom:
                return self._call_tf(
                    x,
                    y=y,
                    sample_weight=sample_weight,
                    sequence_length=sequence_length,
                )
            text = x["prompts"]
            if (
                keras.ops.is_tensor(text)
                and tuple(text.shape) == (0,)
                and not is_string_dtype(text.dtype)
            ):
                raise ValueError("Expected string prompts.")
        prompts, use_tf = prepare_python_text_inputs(
            x["prompts"],
            self.tokenizer,
            self.canonicalize_text,
            reject_empty=True,
        )
        if use_tf:
            return self._call_tf(
                x,
                y=y,
                sample_weight=sample_weight,
                sequence_length=sequence_length,
            )
        if self.canonicalize_text:
            prompts = (
                self.canonicalize_inputs(prompts)
                if is_custom
                else self._canonicalize_inputs_python(prompts)
            )
        images, y, sample_weight = convert_preprocessing_numeric(
            (x["images"], y, sample_weight)
        )
        return self._tokenize_and_pack(
            prompts, images, y, sample_weight, sequence_length
        )

    @preprocessing_function
    def _call_tf(self, x, y=None, sample_weight=None, sequence_length=None):
        prompts = x["prompts"]
        if self.canonicalize_text:
            prompts = self.canonicalize_inputs(prompts)
        return self._tokenize_and_pack(
            prompts, x["images"], y, sample_weight, sequence_length
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "canonicalize_text": self.canonicalize_text,
            }
        )
        return config
