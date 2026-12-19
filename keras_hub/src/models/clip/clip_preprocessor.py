import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.start_end_packer import StartEndPacker
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.clip.clip_backbone import CLIPBackbone
from keras_hub.src.models.clip.clip_image_converter import CLIPImageConverter
from keras_hub.src.models.clip.clip_tokenizer import CLIPTokenizer
from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import convert_preprocessing_numeric
from keras_hub.src.utils.tensor_utils import in_no_convert_scope
from keras_hub.src.utils.tensor_utils import prepare_python_text_inputs
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import try_import_tensorflow

tf = try_import_tensorflow()


@keras_hub_export("keras_hub.models.CLIPPreprocessor")
class CLIPPreprocessor(CausalLMPreprocessor):
    """CLIP preprocessor.

    This preprocessing layer will do 2 things:

    This preprocessing layer is meant for use with
    `keras_hub.models.CLIPBackbone`. By default, it will take in batches of
    strings and images, and return token ids and resized images.

    Args:
        tokenizer: A `keras_hub.models.CLIPTokenizer` instance.
        image_converter: A `keras_hub.models.CLIPImageConverter` instance.
        sequence_length: The length of the packed inputs.
        add_start_token: If `True`, the preprocessor will prepend the tokenizer
            start token to each input sequence.
        add_end_token: If `True`, the preprocessor will append the tokenizer
            end token to each input sequence.
        to_lower: bool. Whether to lower the inputs.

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
    preprocessor = keras_hub.models.CLIPPreprocessor.from_preset(
        "clip_vit_base_patch16"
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

    backbone_cls = CLIPBackbone
    tokenizer_cls = CLIPTokenizer
    image_converter_cls = CLIPImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=77,
        add_start_token=True,
        add_end_token=True,
        to_lower=True,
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
        self.to_lower = to_lower

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.packer = StartEndPacker(
            start_value=self.tokenizer.start_token_id,
            end_value=self.tokenizer.end_token_id,
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.sequence_length,
            return_padding_mask=True,
        )
        self.built = True

    def _tokenize_and_pack(
        self, prompts, images, y, sample_weight, sequence_length
    ):
        sequence_length = sequence_length or self.sequence_length
        prompts = self.tokenizer(prompts)
        if images is not None and self.image_converter:
            images = self.image_converter(images)
        token_ids, padding_mask = self.packer(
            prompts,
            sequence_length=sequence_length,
            add_start_value=self.add_start_token,
            add_end_value=self.add_end_token,
        )
        x = {
            "token_ids": token_ids,
            "padding_mask": padding_mask,
            "images": images,
        }
        return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)

    def _call_python(self, x, y=None, sample_weight=None, sequence_length=None):
        prompts, use_tf = prepare_python_text_inputs(
            x["prompts"], self.tokenizer, self.to_lower
        )
        if use_tf:
            return self._call_tf(
                x,
                y=y,
                sample_weight=sample_weight,
                sequence_length=sequence_length,
            )
        try:
            if (
                not self.to_lower
                and tf is not None
                and (
                    isinstance(prompts, bytes)
                    or (
                        isinstance(prompts, list)
                        and any(isinstance(t, bytes) for t in prompts)
                    )
                )
            ):
                items, batch, _ = canonicalize_python_string_inputs(prompts)
                prompts = items if batch else items[0]
            if self.to_lower:
                prompts = ascii_lower_python_strings(prompts)
        except UnicodeDecodeError:
            if (
                tf is not None
                and not in_no_convert_scope()
                and self.tokenizer._use_tf_workflow()
            ):
                return self._call_tf(
                    x,
                    y=y,
                    sample_weight=sample_weight,
                    sequence_length=sequence_length,
                )
            raise
        images, y, sample_weight = convert_preprocessing_numeric(
            (x["images"], y, sample_weight)
        )
        return self._tokenize_and_pack(
            prompts, images, y, sample_weight, sequence_length
        )

    @preprocessing_function
    def _call_tf(self, x, y=None, sample_weight=None, sequence_length=None):
        prompts = x["prompts"]
        if self.to_lower:
            prompts = tf.strings.lower(prompts)
        return self._tokenize_and_pack(
            prompts, x["images"], y, sample_weight, sequence_length
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "to_lower": self.to_lower,
            }
        )
        return config
