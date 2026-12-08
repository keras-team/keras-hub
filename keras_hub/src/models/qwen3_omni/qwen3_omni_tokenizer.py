from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.qwen3_omni.qwen3_omni_backbone import (
    Qwen3OmniBackbone,
)
from keras_hub.src.tokenizers.byte_pair_tokenizer import BytePairTokenizer

# Marked `"special": true` in the HF `tokenizer_config.json`, so HF strips
# them with `skip_special_tokens=True`. `<think>` and `</think>` are not.
EXTRA_SPECIAL_TOKENS = (
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_pad|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
)


@keras_hub_export(
    [
        "keras_hub.tokenizers.Qwen3OmniTokenizer",
        "keras_hub.models.Qwen3OmniTokenizer",
    ]
)
class Qwen3OmniTokenizer(BytePairTokenizer):
    """Tokenizer for Qwen3-Omni model.

    This tokenizer implements byte-pair encoding (BPE) for Qwen3-Omni models.

    Args:
        vocabulary: Dictionary mapping tokens to token IDs, or path to
            vocabulary file.
        merges: List of BPE merges, or path to merges file.
        **kwargs: Additional keyword arguments passed to the parent
            `BytePairTokenizer` class.

    Examples:
    TODO: Update once presets registered
    ```python
    # Load a preset tokenizer
    tokenizer = keras_hub.tokenizers.Qwen3OmniTokenizer.from_preset(
        "qwen3_omni_30b_a3b_thinking_en"
    )

    # Tokenize text
    tokenizer("The quick brown fox jumps.")
    ```
    """

    backbone_cls = Qwen3OmniBackbone

    def __init__(
        self,
        vocabulary=None,
        merges=None,
        **kwargs,
    ):
        self._add_special_token("<|im_end|>", "end_token")
        self._add_special_token("<|endoftext|>", "pad_token")
        # The second end token in the HF `generation_config.json`.
        self._add_special_token("<|endoftext|>", "end_token2")
        self._add_special_token("<|im_start|>", "im_start_token")
        self._add_special_token("<|vision_start|>", "vision_start_token")
        self._add_special_token("<|vision_end|>", "vision_end_token")
        self._add_special_token("<|image_pad|>", "image_token")
        self._add_special_token("<|video_pad|>", "video_token")
        self._add_special_token("<|audio_start|>", "audio_start_token")
        self._add_special_token("<|audio_end|>", "audio_end_token")
        self._add_special_token("<|audio_pad|>", "audio_token")

        self.start_token_id = None
        self.start_token = None

        super().__init__(
            vocabulary=vocabulary,
            merges=merges,
            **kwargs,
        )

    @property
    def special_token_ids(self):
        # The other HF special tokens are not registered, since a vocabulary
        # without them would then fail to load. They are still stripped from
        # generated text.
        ids = super().special_token_ids
        vocabulary = self.vocabulary or {}
        extra = [vocabulary[t] for t in EXTRA_SPECIAL_TOKENS if t in vocabulary]
        return ids + extra
