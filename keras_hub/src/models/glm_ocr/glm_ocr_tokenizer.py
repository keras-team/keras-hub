import numpy as np
import tokenizers
from tokenizers import pre_tokenizers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.glm_ocr.glm_ocr_backbone import GlmOcrBackbone
from keras_hub.src.tokenizers.byte_pair_tokenizer import (
    SPLIT_PATTERN_TOKENIZERS,
)
from keras_hub.src.tokenizers.byte_pair_tokenizer import BytePairTokenizer
from keras_hub.src.utils.tensor_utils import convert_to_ragged_batch
from keras_hub.src.utils.tensor_utils import is_int_dtype
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf

_EXTRA_SPECIAL_TOKENS = (
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|assistant|>",
    "<|observation|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
    "<|code_prefix|>",
    "<|code_middle|>",
    "<|code_suffix|>",
    "/nothink",
)
_NON_SPECIAL_ADDED_TOKENS = (
    "<|begin_of_video|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|begin_of_box|>",
    "<|end_of_box|>",
)


@keras_hub_export(
    [
        "keras_hub.tokenizers.GlmOcrTokenizer",
        "keras_hub.models.GlmOcrTokenizer",
    ]
)
class GlmOcrTokenizer(BytePairTokenizer):
    """A byte-pair encoding tokenizer for GLM-OCR.

    The tokenizer preserves the checkpoint's added tokens during encoding.
    Generation stops on either `"<|endoftext|>"` or `"<|user|>"`. Image and
    video placeholders are available as `image_token` and `video_token`
    and are kept in generated text.

    The TensorFlow workflow calls the Python tokenizer, so SavedModel export
    is unsupported.

    Args:
        vocabulary: Dictionary mapping tokens to ids, or a path to a
            vocabulary JSON file. Defaults to `None`.
        merges: List of BPE merges, or path to a merges file. Defaults to
            `None`.
        unsplittable_tokens: List of tokens to keep intact during encoding.
            Defaults to `None`, which uses the GLM-OCR added tokens.

    Call arguments:
        inputs: A string or a batch of strings.

    Returns:
        A sequence or batch of sequences of token ids.

    Examples:

    ```python
    # Pretrained GLM-OCR tokenizer.
    tokenizer = keras_hub.tokenizers.GlmOcrTokenizer.from_preset(
        "hf://zai-org/GLM-OCR"
    )
    tokenizer("Text Recognition:")

    # Custom vocabulary.
    tokenizer = keras_hub.tokenizers.GlmOcrTokenizer(
        vocabulary={
            "<|endoftext|>": 0, "<|user|>": 1, "<|begin_of_image|>": 2,
            "<|end_of_image|>": 3, "<|image|>": 4, "<|video|>": 5, "a": 6,
        },
        merges=[],
    )
    tokenizer("a<|image|>")
    ```
    """

    backbone_cls = GlmOcrBackbone

    def __init__(
        self, vocabulary=None, merges=None, unsplittable_tokens=None, **kwargs
    ):
        self._add_special_token("<|endoftext|>", "end_token")
        self._add_special_token("<|endoftext|>", "pad_token")
        self._add_special_token("<|user|>", "end_token2")
        self._add_special_token("<|begin_of_image|>", "vision_start_token")
        self._add_special_token("<|end_of_image|>", "vision_end_token")
        self._add_special_token("<|image|>", "image_token")
        self._add_special_token("<|video|>", "video_token")
        self.start_token = None
        self.start_token_id = None
        self._unsplittable_tokens_arg = unsplittable_tokens
        if unsplittable_tokens is None:
            unsplittable_tokens = (
                self.special_tokens
                + list(_NON_SPECIAL_ADDED_TOKENS)
                + [self.image_token, self.video_token]
            )
        super().__init__(
            vocabulary=vocabulary,
            merges=merges,
            unsplittable_tokens=unsplittable_tokens,
            **kwargs,
        )

    @property
    def special_tokens(self):
        tokens = set(super().special_tokens).union(_EXTRA_SPECIAL_TOKENS)
        return sorted(tokens - {self.image_token, self.video_token})

    @property
    def special_token_ids(self):
        ids = set(super().special_token_ids)
        ids.difference_update((self.image_token_id, self.video_token_id))
        ids.update(
            self.vocabulary[token]
            for token in _EXTRA_SPECIAL_TOKENS
            if token in self.vocabulary
        )
        return sorted(ids)

    def _set_vocabulary_and_merges_tokenizers(self, vocabulary, merges):
        unsplittable_tokens = self.unsplittable_tokens
        self.unsplittable_tokens = [
            token for token in unsplittable_tokens if token in vocabulary
        ]
        try:
            super()._set_vocabulary_and_merges_tokenizers(vocabulary, merges)
        finally:
            self.unsplittable_tokens = unsplittable_tokens
        self._tokenizer.model.ignore_merges = True
        self._tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    tokenizers.Regex(SPLIT_PATTERN_TOKENIZERS),
                    behavior="isolated",
                ),
                pre_tokenizers.ByteLevel(
                    add_prefix_space=self.add_prefix_space, use_regex=False
                ),
            ]
        )

    def _set_vocabulary_and_merges_tf(self, vocabulary, merges):
        # The TensorFlow callbacks use the same tokenizer as the Python path.
        self._clear_tf_state()

    @preprocessing_function
    def _tokenize_tf(self, inputs):
        self._maybe_initialized_tokenizers()
        inputs = tf.convert_to_tensor(inputs)
        rank = inputs.shape.rank
        if rank not in (0, 1):
            raise ValueError(
                "`tokenize()` requires a scalar or batch of strings."
            )

        def encode(values):
            rows = self._tokenize_tokenizers(
                [value.decode("utf-8") for value in values]
            )
            return (
                np.asarray(
                    [token for row in rows for token in row], dtype=dtype
                ),
                np.asarray([len(row) for row in rows], dtype="int64"),
            )

        dtype = (
            self.compute_dtype if is_int_dtype(self.compute_dtype) else object
        )
        values, lengths = tf.numpy_function(
            encode,
            [tf.reshape(inputs, [-1])],
            [tf.as_dtype(self.compute_dtype), tf.int64],
        )
        tokens = tf.RaggedTensor.from_row_lengths(
            tf.ensure_shape(values, [None]), tf.ensure_shape(lengths, [None])
        )
        if self.sequence_length:
            tokens = tokens.to_tensor(
                shape=[None, self.sequence_length],
                default_value=self._get_pad_value(),
            )
        return tokens[0] if rank == 0 else tokens

    @preprocessing_function
    def _detokenize_tf(self, inputs):
        self._maybe_initialized_tokenizers()
        inputs, unbatched, _ = convert_to_ragged_batch(inputs)

        def decode(values, splits):
            rows = [
                values[start:end].tolist()
                for start, end in zip(splits[:-1], splits[1:])
            ]
            texts = self._tokenizer.decode_batch(
                rows, skip_special_tokens=False
            )
            return np.asarray(
                [text.encode("utf-8") for text in texts], dtype=object
            )

        outputs = tf.numpy_function(
            decode, [inputs.flat_values, inputs.row_splits], tf.string
        )
        outputs = tf.ensure_shape(outputs, [inputs.shape[0]])
        return outputs[0] if unbatched else outputs

    def get_config(self):
        config = super().get_config()
        config["unsplittable_tokens"] = self._unsplittable_tokens_arg
        return config
