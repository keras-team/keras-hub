"""Tokenizer for TIPSv2 models."""

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.tipsv2.tipsv2_backbone import TIPSv2Backbone
from keras_hub.src.tokenizers.sentence_piece_tokenizer import (
    SentencePieceTokenizer,
)
from keras_hub.src.utils.tensor_utils import canonicalize_python_string_inputs
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export(
    [
        "keras_hub.tokenizers.TIPSv2Tokenizer",
        "keras_hub.models.TIPSv2Tokenizer",
    ]
)
class TIPSv2Tokenizer(SentencePieceTokenizer):
    """TIPSv2 tokenizer layer based on SentencePiece.

    This tokenizer wraps a SentencePiece model for TIPSv2 text encoding.
    Unlike CLIP/SigLIP, TIPSv2 does not add BOS/EOS tokens. Input text is
    lowercased before tokenization by default, matching the reference
    TIPSv2 tokenizer; the SentencePiece vocabulary itself is case-sensitive.

    If input is a batch of strings (rank > 0), the layer will output a
    `tf.RaggedTensor` where the last dimension is ragged.

    If input is a scalar string (rank == 0), the layer will output a dense
    `tf.Tensor` with static shape `[None]`.

    Args:
        proto: Either a `string` path to a SentencePiece proto file, or a
            `bytes` object with a serialized SentencePiece proto.
        lowercase: bool. If `True`, the input text is lowercased before
            tokenization. Defaults to `True`.

    Examples:
    ```python
    tokenizer = keras_hub.models.TIPSv2Tokenizer.from_preset(
        "tipsv2_b14"
    )
    tokenizer("a photo of a cat")
    ```
    """

    backbone_cls = TIPSv2Backbone

    def __init__(self, proto, lowercase=True, **kwargs):
        self._add_special_token("<unk>", "unknown_token")
        self._add_special_token("<pad>", "pad_token")
        super().__init__(proto=proto, **kwargs)
        self.lowercase = lowercase

    @preprocessing_function
    def _tokenize_tf(self, inputs):
        if self.lowercase:
            inputs = tf.strings.lower(
                tf.convert_to_tensor(inputs), encoding="utf-8"
            )
        return super()._tokenize_tf(inputs)

    def _tokenize_spm(self, inputs):
        if self.lowercase:
            strings, batched, outer_shape = canonicalize_python_string_inputs(
                inputs
            )
            # Rank >= 2 inputs are left as-is so the parent raises its usual
            # error for them.
            if outer_shape is None:
                strings = [s.lower() for s in strings]
                inputs = strings if batched else strings[0]
        return super()._tokenize_spm(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"lowercase": self.lowercase})
        return config
